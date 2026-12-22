"""Verify which mutually exclusive Engine::launch branch was compiled.

Opening a window and running the engine separately both succeed with a
development launcher. The production binary must contain its resource name,
not the development Python module. Check the installed executable, not the
build directory. This is complementary to the end-to-end FITS smoke test.
"""
from pathlib import Path
import sys


def check(path):
    binary = path.read_bytes()
    if b'pyroddier-engine' not in binary or b'src.desktop_engine' in binary:
        raise RuntimeError('Build the launcher with --features custom-protocol')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
