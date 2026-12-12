"""Bundle previews and original metrics into one self-contained local HTML report."""

from pathlib import Path
import json, csv, sys

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")


def rows(name):
    return list(csv.DictReader((base / (name + ".csv")).open()))


doc = (Path(__file__).resolve().parent / "view.html").read_text()
meta = {a: rows(a) for a in ("summary", "episodes", "paired", "table_s4")}
photos = (base / "photos.json").read_text()
(base / "index.html").write_text(
    doc.replace("/*METRICS*/", json.dumps(meta)).replace("/*PHOTOS*/", photos)
)
