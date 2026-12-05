from googleapiclient.http import MediaIoBaseDownload
import hashlib
from pathlib import Path

from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build


ROOT = Path(__file__).resolve().parents[1]

SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly"
]

FOLDER_ID = "1sQSQLROy_bqk-zonR8cynFMWiXwYwGEM"

CREDENTIALS_PATH = ROOT / "credentials.json"
TOKEN_PATH = ROOT / "token.json"


def get_drive_service():

    creds = None

    # Reuse saved authentication
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(
            str(TOKEN_PATH), SCOPES
        )

    # Refresh expired authentication
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            creds = None

    # Log in only when necessary
    if not creds or not creds.valid:

        flow = InstalledAppFlow.from_client_secrets_file(
            str(CREDENTIALS_PATH),
            SCOPES
        )

        creds = flow.run_local_server(port=0)

    # Save authentication locally
    TOKEN_PATH.write_text(
        creds.to_json(),
        encoding="utf-8"
    )

    return build("drive", "v3", credentials=creds)


def list_folder(folder_id=FOLDER_ID):

    service = get_drive_service()

    files = []
    page_token = None

    while True:

        results = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            fields="nextPageToken, files(id,name,mimeType,size)",
            pageSize=100,
            pageToken=page_token,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True
        ).execute()

        files.extend(results.get("files", []))

        page_token = results.get("nextPageToken")

        if not page_token:
            break

    return files

def download_file(file_id, destination, expected_sha256=None):

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Reuse an existing verified file
    if destination.exists() and expected_sha256:
        actual_hash = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()

        if actual_hash == expected_sha256:
            print("Using verified cached file:", destination.name)
            return destination

    service = get_drive_service()

    request = service.files().get_media(
        fileId=file_id,
        supportsAllDrives=True
    )

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    with temporary.open("wb") as file:

        downloader = MediaIoBaseDownload(file, request)
        done = False

        while not done:
            status, done = downloader.next_chunk()

            if status:
                print(f"Download: {int(status.progress() * 100)}%")

    if expected_sha256:
        actual_hash = hashlib.sha256(
            temporary.read_bytes()
        ).hexdigest()

        if actual_hash != expected_sha256:
            temporary.unlink()
            raise ValueError("File integrity verification failed.")

    temporary.replace(destination)

    print("File saved:", destination)

    return destination

def find_file_by_path(relative_path):

    current_id = FOLDER_ID

    parts = Path(relative_path).parts

    for part in parts:

        items = list_folder(current_id)

        matches = [
            item for item in items
            if item["name"] == part
        ]

        if not matches:
            raise FileNotFoundError(
                f"Drive path not found: {relative_path}"
            )

        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous Drive path: {relative_path}"
            )

        current_id = matches[0]["id"]

    return current_id
