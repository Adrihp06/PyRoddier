"""Build the desktop engine using the current interpreter, from the project root."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT/'desktop/src-tauri'


def build_native(local=False):
    extension = {'win32': 'dll', 'darwin': 'dylib'}.get(sys.platform, 'so')
    out = ROOT/'src/core'/('_inverse.'+extension)
    source = ROOT/'native/inverse.cpp'
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp)/out.name
        if sys.platform == 'win32':
            args = ['cl', '/std:c++20', '/O2', '/fp:strict', '/EHsc', '/LD', source, '/Fe:'+str(target)]
        else:
            link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
            args = [os.getenv('CXX', 'c++'), '-std=c++20', '-O3', '-ffp-contract=off',
                    '-pthread', link, '-fPIC', source, '-o', target]
            if local:
                args.append('-march=native')
        subprocess.run(args, cwd=tmp, check=True)
        target.replace(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-only', action='store_true')
    parser.add_argument('--local', action='store_true', help='Optimize for this CPU only. Do not distribute.')
    args = parser.parse_args()
    native = build_native(args.local)
    if args.native_only:
        return
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--onedir',
                        '--paths', str(ROOT), '--specpath', work, '--workpath', work,
                        '--distpath', work+'/dist', '--name', 'pyroddier-engine',
                        '--exclude-module', 'PyQt5', '--exclude-module', 'matplotlib',
                        '--add-binary', f'{native}:src/core', str(ROOT/'src/desktop_engine.py')],
                       cwd=ROOT, check=True)
        target = DESKTOP/'engine'
        if target.is_dir():
            shutil.rmtree(target)
        shutil.copytree(Path(work)/'dist/pyroddier-engine', target, symlinks=True)


if __name__ == '__main__':
    main()
