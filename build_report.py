"""Build an offline report from the verified 2026-12-12 validation run."""
import argparse
import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(folder):
    def read(name, n):
        with (folder / (name + '.csv')).open(encoding='utf8', newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != n:
            raise ValueError((name, len(rows), n))
        return rows

    audit = read('stream_audit', 360)
    assert sum(int(r['frames']) for r in audit) == 328116
    checks = json.loads((folder / 'independent_checks.json').read_text())
    assert len(checks) == 18 and all(c['csv_checked'] for c in checks)
    images = {p.stem: base64.b64encode(p.read_bytes()).decode('ascii')
              for p in sorted((folder / 'examples').glob('*.jpg'))}
    assert len(images) == 27
    data = dict(rows=read('metrics_all_stages', 96), delta=read('paired_bootstrap', 96),
                curves=read('metrics_over_time', 480), physical=read('physics_summary', 12),
                failures=read('physics_unstable', 19), images=images)
    page = (ROOT / 'report_template.html').read_text(encoding='utf8')
    page = page.replace('__REPORT_DATA__', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
    target = folder / 'report.html'
    target.write_text(page, encoding='utf8')
    print(target, target.stat().st_size, 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, nargs='?', default=ROOT / 'results')
    build(parser.parse_args().folder)
