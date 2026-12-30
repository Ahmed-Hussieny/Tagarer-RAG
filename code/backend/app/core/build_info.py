"""What is actually running: python -m app.core.build_info

Prints a fingerprint of the backend code, the retrieval index and the settings that change answers. Run it
in the container and in a checkout: equal "code" values mean the same source. Only names and switches are
printed, never keys, addresses or credentials. Uses the standard library alone, so it runs anywhere.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3

_ROOT = Path(__file__).resolve().parents[1]
_SWITCHES = ("PAGE_INDEX_RETRIEVAL", "PAGE_EVIDENCE_RETRIEVAL", "ANSWER_REPAIR", "RESEARCH_TRACE", "ENVIRONMENT", "AI_PROVIDER")
_MODELS = ("OPENAI_LLM_MODEL", "LLM_FAST_MODEL", "LLM_BIG_MODEL", "OPENAI_EMBEDDING_MODEL")


@lru_cache(maxsize=1)
def code() -> str:
    """Hash of every Python file of the application, independent of line endings and timestamps."""
    digest = hashlib.sha256()
    for path in sorted(_ROOT.rglob("*.py"), key=lambda item: item.relative_to(_ROOT).as_posix()):
        digest.update(path.relative_to(_ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def _query(path: Path, sql: str):
    try:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            return db.execute(sql).fetchone()
    except sqlite3.Error:
        return None


def describe() -> dict:
    folder = Path(__file__).resolve().parents[2] / "storage" / "library"
    index = Path(os.getenv("PAGE_INDEX_PATH") or folder / "pages.sqlite")
    library = _query(folder / "reports.sqlite", "SELECT revision FROM state WHERE id=1") if (folder / "reports.sqlite").is_file() else None
    pages = _query(index, "SELECT revision,version,pages FROM meta") if index.is_file() else None
    return dict(
        code=code(), commit=os.getenv("GIT_COMMIT", "not recorded in the image"),
        switches={name: os.environ[name] for name in _SWITCHES if name in os.environ},
        models={name: os.environ[name] for name in _MODELS if name in os.environ},
        library_revision=library and str(library[0])[:12],
        page_index=pages and dict(revision=str(pages[0])[:12], version=pages[1], pages=pages[2], matches_library=bool(library and library[0] == pages[0])),
    )


if __name__ == "__main__":
    print(json.dumps(describe(), ensure_ascii=False, indent=1))
