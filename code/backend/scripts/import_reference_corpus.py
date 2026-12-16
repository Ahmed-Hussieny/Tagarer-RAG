"""Import a directory of OCR-ready PDFs/TXTs into the shared RAG corpus.

Run from the backend directory so app settings load its .env file:
  python scripts/import_reference_corpus.py /path/to/corpus \
    --base-url https://ai.tagarer.com/api/v1

Files are uploaded sequentially under the service's safe upload rate limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import jwt

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
from app.core.config import settings

ALLOWED = {".pdf", ".txt", ".docx"}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing OCR-ready documents")
    parser.add_argument("--base-url", default=os.getenv("AI_API_BASE_URL", "http://localhost:8000/api/v1"))
    parser.add_argument("--manifest", type=Path, help="Optional JSON checkpoint file for safe resume")
    args = parser.parse_args()

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"Not a directory: {folder}")
    base_url = args.base_url.rstrip("/")
    if not base_url.endswith("/api/v1"):
        parser.error("--base-url must end with /api/v1")
    if not settings.JWT_SECRET_KEY or settings.JWT_SECRET_KEY == "changeme-rotate-in-production":
        parser.error("Set the same production JWT_SECRET_KEY used by the AI service")

    manifest_path = args.manifest.expanduser().resolve() if args.manifest else None
    imported: set[str] = set()
    if manifest_path and manifest_path.exists():
        imported = set(json.loads(manifest_path.read_text()).get("sha256", []))

    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED)
    if not files:
        print("No PDF, TXT or DOCX files found.")
        return 0

    def make_token() -> str:
        expires = datetime.now(UTC) + timedelta(hours=1)
        return jwt.encode(
            {"sub": "reference-corpus-importer", "role": "admin", "exp": expires},
            settings.JWT_SECRET_KEY,
            algorithm=settings.JWT_ALGORITHM,
        )

    headers = {"Authorization": f"Bearer {make_token()}"}
    token_issued_at = time.monotonic()
    uploaded = skipped = failed = 0
    manifest_hashes = set(imported)
    timeout = httpx.Timeout(180.0, connect=20.0)

    with httpx.Client(timeout=timeout) as client:
        for index, path in enumerate(files, start=1):
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest in imported:
                skipped += 1
                print(f"[{index}/{len(files)}] already imported: {path.relative_to(folder)}")
                continue

            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            attempts = 0
            refreshed_after_401 = False
            while True:
                # Refresh proactively; this import can take several hours.
                if time.monotonic() - token_issued_at >= 45 * 60:
                    headers["Authorization"] = f"Bearer {make_token()}"
                    token_issued_at = time.monotonic()

                attempts += 1
                try:
                    response = client.post(
                        f"{base_url}/upload/shared",
                        headers=headers,
                        files={"file": (path.name, content, mime)},
                    )
                    if response.status_code == 401:
                        if refreshed_after_401:
                            print(
                                f"[{index}/{len(files)}] failed: {path.relative_to(folder)} "
                                "(401 after refreshing token; verify the server JWT secret)."
                            )
                            print("Aborting import so the remaining files are not retried with invalid credentials.")
                            return 1
                        headers["Authorization"] = f"Bearer {make_token()}"
                        token_issued_at = time.monotonic()
                        refreshed_after_401 = True
                        print(f"[{index}/{len(files)}] token refreshed after 401; retrying once")
                        continue
                    if response.status_code == 429 and attempts < 4:
                        time.sleep(max(6.2, float(response.headers.get("Retry-After", "60"))))
                        continue
                    response.raise_for_status()
                    result = response.json()
                    uploaded += 1
                    manifest_hashes.add(digest)
                    if manifest_path:
                        manifest_path.parent.mkdir(parents=True, exist_ok=True)
                        manifest_path.write_text(json.dumps({"sha256": sorted(manifest_hashes)}, indent=2))
                    print(f"[{index}/{len(files)}] {result.get('status', 'accepted')}: {path.relative_to(folder)}")
                    break
                except Exception as exc:
                    failed += 1
                    print(f"[{index}/{len(files)}] failed: {path.relative_to(folder)} ({exc})")
                    break
            time.sleep(6.2)

    print(f"Done. Uploaded: {uploaded}; skipped: {skipped}; failed: {failed}.")
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
