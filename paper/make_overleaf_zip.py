"""Pack the paper for Overleaf: python paper/make_overleaf_zip.py  ->  paper/echo_paper_overleaf.zip

Upload the zip on overleaf.com with New Project > Upload Project. Overleaf has IEEEtran.cls,
so the paper compiles in the official IEEE conference format there.
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "echo_paper_overleaf.zip"

files = [HERE / "echo_paper.tex", HERE / "references.bib", HERE / "generated" / "macros.tex"]
files += sorted((HERE / "generated" / "tables").glob("*.tex"))
files += sorted((HERE / "generated" / "figures").glob("*.pdf"))

missing = [f for f in files[:3] if not f.exists()]
if missing:
    raise SystemExit(f"Missing {', '.join(str(m) for m in missing)}. Run python paper/run_experiments.py first.")

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f.relative_to(HERE).as_posix())
print(f"Wrote {OUT} ({len(files)} files)")
