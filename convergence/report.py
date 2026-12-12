"""Single-file, offline result viewer for the locked ARX2 study."""
import base64
import csv
import json
from pathlib import Path
D=Path(__file__).resolve().parent

def read(f):
    with (D/(f+'.csv')).open(newline='') as h:
        return list(csv.DictReader(h))

data=dict(scores=read('scorecard'),motion=read('sensitivity'),gate=read('gate_visual/gate_grid'),
          vision=read('gate_visual/thresholds'),ctrl=read('controls'),cases=read('cases'))
s=(D/'template.html').read_text()
s=s.replace('/*data*/',json.dumps(data,ensure_ascii=False,separators=(',',':')))
s=s.replace('/*photo*/',base64.b64encode((D/'non_target/evidence.jpg').read_bytes()).decode())
(D/'index.html').write_text(s)
