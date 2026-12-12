"""Copy at the pinned revision from an already checked-out upstream."""

import hashlib, sys
from pathlib import Path

src = Path(sys.argv[1]) / "src/robosimready/evaluation/demos"
root = Path(__file__).resolve().parent / "pinned"
root.mkdir(parents=True, exist_ok=True)
for filename, digest in {
    "metrics.py": "5bb551ae0cd623fb9e07053cc2b9de1346e220b3a6fb7f87a1958dcc3dfbc2c5",
    "controls.py": "b52b0125eca9281120c621c55ce187fb4b123cc718af61d4aae53b3bb3dfb35b",
    "recording.py": "65c92536f0de3a1383cb2dd8eea2021cb49a17e557f25ebd21e4b984aaa01a82",
}.items():
    data = (src / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Wrong upstream version: " + filename)
    dest = root / filename
    if not dest.exists():
        dest.write_bytes(data)
    if dest.read_bytes() != data:
        raise ValueError("Existing copy differs: " + str(dest))
print("Verified RoboSimReady 7f2aa14")
