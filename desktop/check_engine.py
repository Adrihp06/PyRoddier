"""Exercise the installed engine, not the Python source tree. No dependencies."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(folder):
    engine = folder.resolve()/('pyroddier-engine.exe' if os.name == 'nt' else 'pyroddier-engine')
    images = Path(__file__).resolve().parents[1]/'images'
    with tempfile.TemporaryDirectory() as tmp:
        requests = [dict(op='intra', path=str(images/'Intrafocal-0033R.fit')),
                    dict(op='extra', path=str(images/'Extrafocal-0017R.fit')),
                    dict(op='analyze', params=dict(aperture=1500, focal=12000, pitch=13.5, wavelength=555, binning=1)),
                    dict(op='export', path=tmp)]
        data = ''.join(json.dumps(item)+'\n' for item in requests)
        run = subprocess.run([engine], input=data, stdout=subprocess.PIPE, cwd=tmp, encoding='utf-8',
                             env=dict(os.environ, PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1'), check=True, timeout=180)
        responses = [json.loads(line) for line in run.stdout.splitlines()]
        for item in responses:
            if 'error' in item:
                raise RuntimeError(item['error'])
        report = Path(responses[-1]['folder'])/'resultados.json'
        q = json.loads(report.read_text(encoding='utf-8'))
        print(q['version'], q['samples'], q['rms'], q['peak'])
        if not (q['extraction']['native'] and q['samples'] == 23301 and abs(q['rms']-353.454478) < .001
                and abs(q['peak']-.060014) < .00001 and q['fringes'] == 8 and q['wr_psf']):
            raise RuntimeError('Unexpected T150 reconstruction')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
