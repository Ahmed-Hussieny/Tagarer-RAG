"""Install only the bundled, known snapshot on the persistent documents volume."""
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from app.core.report_library import DEFAULT,database

SHA256="344c8ec4a6cc84ec4a9aedd3598e7732649d7de5d00c9d228b19665d656ce735"

def install():
    os.umask(0o077)
    DEFAULT.parent.mkdir(parents=True,exist_ok=True)
    if DEFAULT.exists():
        raise SystemExit("A library already exists. Import new TXT files from Admin. Refusing overwrite.")
    if shutil.disk_usage(DEFAULT.parent).free<2*1024**3:
        raise SystemExit("Need at least 2 GiB of free space.")
    with tempfile.TemporaryDirectory(dir=DEFAULT.parent) as td:
        path=Path(td)/"snapshot.gz"
        h=hashlib.sha256()
        with path.open("wb") as f:
            while block:=sys.stdin.buffer.read(1024**2):
                f.write(block)
                h.update(block)
        if h.hexdigest()!=SHA256:raise SystemExit("Checksum mismatch. No installation.")
        dbfile=path.with_suffix(".sqlite")
        with gzip.open(path,"rb") as inp,dbfile.open("wb") as out:
            shutil.copyfileobj(inp,out,1024**2)
            out.flush()
            os.fsync(out.fileno())
        with database(dbfile) as db:
            if db.execute("PRAGMA quick_check").fetchone()[0]!="ok":raise SystemExit("Corrupt database")
            docs,pages,published=db.execute("SELECT count(*),sum(pages),sum(published) FROM docs").fetchone()
            chunks=db.execute("SELECT count(*) FROM passages").fetchone()[0]
            if (docs,pages,chunks,published)!=(4367,245587,612250,0):raise SystemExit("Invalid catalog")
            if not db.execute("SELECT rowid FROM terms WHERE terms MATCH 'الطاقة' LIMIT 1").fetchone():
                raise SystemExit("Missing search index")
        # Link fails atomically if Admin concurrently created a library.
        os.link(dbfile,DEFAULT)
    print("Installed",docs,"draft reports,",pages,"pages,",chunks,"passages. Publish in Taqarer-Admin.")

if __name__=="__main__":install()

