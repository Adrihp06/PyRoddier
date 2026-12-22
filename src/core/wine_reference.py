"""Optional Linux driver for a user-supplied, unmodified WinRoddier 3.0.

Run only on a private X server: these are GUI events, not a headless Win32 API.
The executable and Wine are never downloaded or packaged by PyRoddier.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from src.core.winroddier import load_reference


OFFICIAL_SHA256 = 'e7482c3fc4f86e62bae3b70acdfac821d4c244fb43424fd8cc8820bee80fa4c5'


def run_original(executable, intra, extra, diameter, focal, pitch, output, cancelled=lambda: False):
    """Use the original automatic threshold, reference wavelength and star at infinity."""
    if not sys.platform.startswith('linux'):
        raise RuntimeError('El controlador Wine requiere Linux. También puede abrir un OPD.')
    for tool in ('wine', 'wineserver', 'Xvfb', 'xdotool'):
        if not shutil.which(tool):
            raise RuntimeError(f'Falta {tool} para WinRoddier 3.0')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    files = ('front.opd', 'full.opd', 'coefficients.txt')
    if any((output/name).exists() for name in files):
        raise FileExistsError('Elija una carpeta de salida nueva')
    if not all(0 < float(value) < 1e6 for value in (diameter, focal, pitch)):
        raise ValueError('Parámetros de instrumento no válidos')
    with tempfile.TemporaryDirectory(prefix='pyroddier-') as tmp:
        root = Path(tmp)
        exe = root/'WinRoddier3Pro.exe'
        shutil.copyfile(executable, exe)
        if hashlib.sha256(exe.read_bytes()).hexdigest() != OFFICIAL_SHA256:
            raise ValueError('El ejecutable no es la versión oficial 3.0 verificada')
        for path, dest in [(intra, 'intra.fit'), (extra, 'extra.fit')]:
            shutil.copyfile(path, root/dest)
        # Xvfb -displayfd atomically allocates a free display. Always override
        # DISPLAY, even if an existing session happens to have the same title.
        auth = root/'Xauthority'
        auth.touch(mode=0o600)
        env = dict(PATH=os.environ['PATH'], HOME=tmp, WINEPREFIX=str(root/'prefix'),
                   XAUTHORITY=str(auth), WINEDEBUG='-all', WINEDLLOVERRIDES='mscoree,mshtml=',
                   LANG='C.UTF-8')
        for key in ('LD_LIBRARY_PATH', 'FONTCONFIG_FILE'):
            if key in os.environ:
                env[key] = os.environ[key]
        # Use a private, pre-authenticated server; never send keys to the user's display.
        import secrets
        import socket
        import struct
        def field(value):
            return struct.pack('>H', len(value)) + value
        auth.write_bytes(b'\xff\xff' + field(socket.gethostname().encode()) + field(b'')
                         + field(b'MIT-MAGIC-COOKIE-1') + field(secrets.token_bytes(16)))
        server = subprocess.Popen(['Xvfb', '-displayfd', '1', '-screen', '0', '1420x960x24',
                                   '-nolisten', 'tcp', '-auth', str(auth), '-noreset'],
                                  env=env, stdout=subprocess.PIPE)
        proc = None
        try:
            number = server.stdout.readline().strip()
            if not number.isdigit():
                raise RuntimeError('No se pudo iniciar Xvfb')
            env['DISPLAY'] = ':' + number.decode()
            proc = subprocess.Popen(['wine', exe.name], cwd=root, env=env)
            deadline = time.monotonic() + 300

            def check():
                if cancelled():
                    raise InterruptedError('Cálculo cancelado')
                if server.poll() is not None or proc.poll() is not None:
                    raise RuntimeError('Wine o Xvfb se cerró antes de exportar')
                if time.monotonic() > deadline:
                    raise TimeoutError('WinRoddier no terminó en 300 s')

            def x(*args, search=False):
                check()
                return subprocess.run(['xdotool', *map(str, args)], env=env, timeout=6,
                                      check=not search, stdout=subprocess.PIPE).stdout

            def visible(title):
                return bool(x('search', '--onlyvisible', '--name', title, search=True))

            def wait_for(predicate):
                while not predicate():
                    check()
                    time.sleep(.25)

            def click(a, b):
                x('mousemove', a, b, 'click', '1', 'sleep', '.25')

            def enter(name):
                x('key', 'End', 'shift+Home')
                x('type', '--delay', '55', name)
                x('key', 'Return')

            def export(name, menu_y):
                click(22, 41)
                click(107, menu_y)
                time.sleep(.5)
                click(702, 447)
                enter(Path(name).stem)
                wait_for(lambda: (root/name).is_file())
                time.sleep(.7)

            wait_for(lambda: visible('^WinRoddier 3.0$'))
            time.sleep(1)
            for key, name in [('ctrl+o', 'intra.fit'), ('ctrl+alt+o', 'extra.fit')]:
                x('key', key, 'sleep', '.8')
                enter(name)
                time.sleep(2)
            click(22, 99)
            wait_for(lambda: visible('Param.*tres du test'))
            click(551, 161)
            for y, value in [(216, diameter), (242, focal), (357, pitch)]:
                click(605, y)
                x('key', 'End', 'shift+Home')
                x('type', '--delay', '85', format(float(value), 'g'))
            click(814, 575)
            click(728, 681)
            time.sleep(.6)
            click(45, 100)
            # The Delphi progress window stays mapped even at 100% in Wine.
            wait_for(lambda: visible('Polyn.*mes de Zernike'))
            time.sleep(4)
            export('coefficients.txt', 238)
            export('front.opd', 256)
            for y in (360, 377, 394, 445, 462, 597, 615):
                click(1108, y)
            export('full.opd', 256)
            result = load_reference(root/'front.opd', full=root/'full.opd',
                                    coefficients=root/'coefficients.txt')
            if abs(result['diameter_mm'] - float(diameter)) > .001:
                raise ValueError('Diámetro distinto al solicitado en la salida de WinRoddier')
            for name in files:
                shutil.copyfile(root/name, output/name)
            return result
        finally:
            if proc is not None:
                subprocess.run(['wineserver', '-k'], env=env, check=False)
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=10)
            server.terminate()
            server.wait(timeout=10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['executable', 'intra', 'extra', 'output']:
        parser.add_argument(key, type=Path)
    for key in ['diameter', 'focal', 'pitch']:
        parser.add_argument('--'+key, type=float, required=True)
    result = run_original(**vars(parser.parse_args()))
    nm = result['wavefront'][result['annular_mask']] * result['wavelength_nm']
    print(f'{nm.size} muestras · RMS {nm.std():.4f} nm · PV {nm.max()-nm.min():.4f} nm')
