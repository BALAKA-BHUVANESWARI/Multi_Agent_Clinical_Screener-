"""Gmail delivery (OAuth, gmail.send scope only).

This is a plain service, not an agent. Only the `gmail_delivery` node of the workflow calls it,
and it re-checks the approval record itself before doing anything.
"""

import base64
import html
import os
from email.message import EmailMessage

from app.config import get_settings
from app.services import approval_service
from app.services.observability import log_event, redact, span
from app.services.report_generator import version_hash

SCOPES = ["https://www.googleapis.com/auth/gmail.send"]


class GmailSendFailed(Exception):
    """The message was definitely NOT sent."""


class GmailSendUncertain(Exception):
    """The request left our machine but we do not know whether Gmail sent the message."""


class ApprovalRequired(Exception):
    """There is no valid human approval for this exact recipient, subject and body."""


def _save_token(credentials) -> None:
    path = get_settings().gmail_token_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(credentials.to_json(), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def authorize() -> None:
    """Run the one-time interactive OAuth consent flow (opens a browser)."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    path = get_settings().gmail_credentials_path
    if not path.exists():
        raise GmailSendFailed(f"OAuth client file not found at {path}. See 'Gmail OAuth configuration' in README.md.")
    flow = InstalledAppFlow.from_client_secrets_file(str(path), SCOPES)
    # select_account: without it Google silently uses whichever account the browser is signed in to.
    _save_token(flow.run_local_server(port=0, prompt="select_account consent"))


def _load_credentials():
    from google.auth.exceptions import RefreshError, TransportError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    path = get_settings().gmail_token_path
    if not path.exists():
        raise GmailSendFailed("Gmail is not authorised yet. Run: python -m app.main gmail-auth")
    try:
        credentials = Credentials.from_authorized_user_file(str(path), SCOPES)
        if not credentials.valid:
            credentials.refresh(Request())
            _save_token(credentials)
    except RefreshError:
        raise GmailSendFailed("Gmail authorisation has expired or was revoked. Run: python -m app.main gmail-auth") from None
    except TransportError:
        raise GmailSendFailed("Could not reach Google to refresh the Gmail token. Check the network and try again.") from None
    except ValueError:
        raise GmailSendFailed("The Gmail token file is invalid. Run: python -m app.main gmail-auth") from None
    return credentials


def build_raw_message(recipient: str, subject: str, body: str) -> str:
    message = EmailMessage()
    message["To"] = recipient
    message["Subject"] = " ".join(subject.split())
    message.set_content(body)
    # Monospace HTML alternative keeps the evidence table aligned in the Gmail web client.
    message.add_alternative(
        f'<pre style="font-family:Consolas,monospace;white-space:pre-wrap">{html.escape(body)}</pre>', subtype="html"
    )
    return base64.urlsafe_b64encode(message.as_bytes()).decode()


def _send_via_api(recipient: str, subject: str, body: str) -> str:
    """Make exactly one send request. Returns the Gmail message id."""
    import google_auth_httplib2
    import httplib2
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError

    credentials = _load_credentials()
    try:
        http = google_auth_httplib2.AuthorizedHttp(credentials, http=httplib2.Http(timeout=get_settings().gmail_timeout_s))
        service = build("gmail", "v1", http=http, cache_discovery=False)
        request = service.users().messages().send(userId="me", body={"raw": build_raw_message(recipient, subject, body)})
    except Exception as exc:
        raise GmailSendFailed(f"Could not prepare the Gmail request: {type(exc).__name__}") from None

    try:
        response = request.execute(num_retries=0)  # never auto-retry a send
    except HttpError as exc:
        status = exc.resp.status
        if 400 <= status < 500 and status != 408:
            raise GmailSendFailed(f"Gmail rejected the request (HTTP {status}): {redact(str(exc.reason))}") from None
        raise GmailSendUncertain(f"Gmail returned HTTP {status}; the message may or may not have been sent.") from None
    except Exception as exc:
        raise GmailSendUncertain(f"{type(exc).__name__} while waiting for Gmail; the message may or may not have been sent.") from None
    return response.get("id", "")


def deliver_approved_report(thread_id: str, recipient: str, subject: str, body: str, approved_hash: str) -> dict:
    """Send the report if, and only if, this exact version is approved and not already sent.

    Returns the delivery row from the audit database (status: sent / failed / uncertain).
    """
    current_hash = version_hash(recipient, subject, body)
    if current_hash != approved_hash or not approval_service.is_approved(thread_id, current_hash):
        raise ApprovalRequired("This recipient, subject and report version have not been approved by a human.")
    if not approval_service.is_valid_email(recipient):
        raise ApprovalRequired("The recipient is not a valid email address.")
    previous = approval_service.find_delivery(thread_id, current_hash)
    would_send = previous is None or previous["status"] == "failed"
    if would_send and approval_service.approval_is_stale(thread_id):
        raise ApprovalRequired("The approval for this report has expired, so nothing was sent. "
                               "Please read the report again and approve it if it is still right.")

    may_send, row = approval_service.claim_delivery(thread_id, current_hash, recipient)
    if not may_send:
        log_event("delivery_blocked", delivery_id=row["delivery_id"], existing_status=row["status"])
        if row["status"] == "sending":
            # A previous process died between claiming and recording the result.
            row = approval_service.finish_delivery(row["delivery_id"], "uncertain",
                                                   error="A previous send attempt was interrupted before its result was recorded.")
        return row

    delivery_id = row["delivery_id"]
    try:
        with span("tool_call", "gmail.messages.send"):
            message_id = _send_via_api(recipient, subject, body)
    except GmailSendFailed as exc:
        return approval_service.finish_delivery(delivery_id, "failed", error=str(exc))
    except GmailSendUncertain as exc:
        return approval_service.finish_delivery(delivery_id, "uncertain", error=str(exc))
    except Exception as exc:
        return approval_service.finish_delivery(delivery_id, "uncertain", error=f"Unexpected {type(exc).__name__} during send.")
    return approval_service.finish_delivery(delivery_id, "sent", message_id=message_id)
