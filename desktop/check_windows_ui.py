"""Exercise the installed WebView2 application and native pickers on a Windows runner."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright, expect
from pywinauto import Application


def wait_for(read, seconds=45):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = read()
        if value:
            return value
        time.sleep(.25)
    raise TimeoutError(read)


def exercise(app, page, output):
    def choose(button, path):
        print('Choosing', path, flush=True)
        button.click()
        dialog = app.window(class_name='#32770', visible_only=True)
        dialog.wait('visible enabled', timeout=30)
        field = dialog.child_window(class_name='Edit', control_id=1148)
        if not field.exists(timeout=1):
            field = dialog.child_window(class_name='Edit', found_index=0)
        field.set_edit_text(str(path))
        dialog.child_window(class_name='Button', control_id=1).click()
        dialog.wait_not('visible', timeout=15)

    page.on('pageerror', lambda e: print('WebView error:', e))
    page.set_default_timeout(45000)
    images = Path(__file__).resolve().parents[1] / 'images'
    for i, name in enumerate(('Intrafocal-0033R.fit', 'Extrafocal-0017R.fit')):
        button = page.locator('.imagewell').nth(i)
        choose(button, images / name)
        button.locator('img').wait_for()
    page.get_by_text('Reconstruir frente', exact=True).click()
    page.locator('.edit-modes').wait_for()
    expect(page.locator('.mode-row')).to_have_count(14)
    expect(page.locator('.figure img')).to_have_count(3)
    expect(page.locator('.metrics')).to_contain_text('353,45')
    page.screenshot(path='results.png')
    page.locator('.edit-modes').click()
    page.locator('#coefficient-21').uncheck()
    page.locator('.back-to-front').click()
    expect(page.locator('.mode-row')).to_have_count(13)
    expect(page.locator('.metrics')).to_contain_text('351,83')
    choose(page.locator('.metrics button'), output)
    report = wait_for(lambda: next(output.glob('*/resultados.json'), None))
    wait_for(lambda: (report.parent / 'zernike.csv').exists())
    data = json.loads(report.read_text(encoding='utf-8'))
    print('Returned from mode editor:', data['version'], data['samples'], data['rms'], data['active'])
    assert data['samples'] == 23301 and abs(data['rms'] - 351.83) < .01
    assert not data['active'][21] and data['extraction']['native']
    for name in ('wavefront.npz', 'front.png', 'interferogram.png', 'psf.png', 'ideal.png', 'zernike.csv'):
        assert (report.parent / name).stat().st_size
    page.locator('.edit-modes').click()
    page.keyboard.press('Escape')
    page.locator('.figure').first.wait_for()
    page.screenshot(path='returned.png')


def run(exe):
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        root = Path(tmp)
        profile = root / 'webview'
        output = root / 'output'
        output.mkdir()
        # Ephemeral port on loopback, only for this process on a disposable runner.
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = dict(os.environ, WEBVIEW2_USER_DATA_FOLDER=str(profile),
                   WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=f'--remote-debugging-port={port}')
        with subprocess.Popen([exe], cwd=root, env=env) as process:
            try:
                endpoint = f'http://127.0.0.1:{port}'

                def ready():
                    if process.poll() is not None:
                        raise RuntimeError(f'Exited: {process.returncode}')
                    try:
                        with urlopen(endpoint + '/json/version', timeout=2) as response:
                            return json.load(response)['webSocketDebuggerUrl']
                    except OSError:
                        return None

                browser = pw.chromium.connect_over_cdp(wait_for(ready, 20))
                page = wait_for(lambda: next((p for context in browser.contexts for p in context.pages), None))
                app = Application(backend='win32').connect(process=process.pid)
                try:
                    exercise(app, page, output)
                except Exception:
                    print('Page:', page.url, page.locator('body').inner_text(timeout=3000)[:800])
                    raise
            finally:
                process.terminate()
                process.wait(timeout=10)
                time.sleep(2)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
