"""Exercise an installed Windows build via UI Automation and native dialogs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from pywinauto import Application, Desktop


def wait_for(read, seconds=45):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = read()
        if value:
            return value
        time.sleep(.25)
    raise TimeoutError(read)


def exercise(process, output):
    app = Application(backend='win32').connect(process=process.pid, timeout=20)
    main = app.window(title_re='PyRoddier.*')
    main.wait('visible', timeout=30)
    window = Desktop(backend='uia').window(handle=main.handle)

    def control(name, kind='Button'):
        return window.child_window(title_re='.*' + name + '.*', control_type=kind)

    def click(name):
        print('Click:', name, flush=True)
        button = control(name)
        button.wait('enabled', timeout=25)
        button.invoke()

    def choose(name, path):
        click(name)
        dialog = app.window(class_name='#32770', visible_only=True)
        dialog.wait('visible enabled', timeout=30)
        time.sleep(1.5)
        for _ in range(4):
            edits = dialog.descendants(class_name='Edit')
            fields = [(e.control_id(), e.window_text(), e.rectangle().top) for e in edits]
            print('Fields:', fields, flush=True)
            # The name field is below the file list, unlike the address/search boxes.
            field = max((e for e in edits if e.is_visible()), key=lambda e: e.rectangle().top)
            field.set_edit_text(str(path))
            time.sleep(.6)
            print('Selection:', field.window_text(), flush=True)
            dialog.child_window(class_name='Button', control_id=1).click()
            time.sleep(1)
            if not dialog.exists(timeout=.5):
                return
        raise RuntimeError(f'Picker still open for {name}')

    images = Path(__file__).resolve().parents[1] / 'images'
    try:
        time.sleep(3)
        print('Title:', main.window_text(), flush=True)
        window.descendants()  # Activate accessibility in WebView2.
        choose('Abrir intrafocal', images / 'Intrafocal-0033R.fit')
        time.sleep(3)
        choose('Abrir extrafocal', images / 'Extrafocal-0017R.fit')
        click('Reconstruir frente')
        control('Editar modos').wait('enabled', timeout=45)
        print('Results:', [c.window_text()[:55] for c in window.descendants(control_type='Text')][:35])
        click('Editar modos')
        control('Volver al frente de onda').wait('enabled', timeout=15)
        boxes = window.descendants(control_type='CheckBox')
        print('Checkboxes:', [(b.element_info.automation_id, b.window_text()) for b in boxes])
        mode = next(b for b in boxes if b.element_info.automation_id == 'coefficient-21'
                    or 'Esférica secundaria' in b.window_text())
        assert mode.get_toggle_state()
        mode.toggle()
        time.sleep(2)
        click('Volver al frente de onda')
        control('Editar modos').wait('enabled', timeout=15)
        choose('Exportar resultados', output)
    finally:
        print('Windows:', [w.window_text() for w in app.windows() if w.is_visible()])
    report = wait_for(lambda: next(output.glob('*/resultados.json'), None))
    wait_for(lambda: (report.parent / 'zernike.csv').exists())
    data = json.loads(report.read_text(encoding='utf-8'))
    print('Returned from mode editor:', data['version'], data['samples'], data['rms'], data['active'])
    assert data['samples'] == 23301 and abs(data['rms'] - 351.83) < .01
    assert not data['active'][21] and data['extraction']['native']
    for name in ('wavefront.npz', 'front.png', 'interferogram.png', 'psf.png', 'ideal.png', 'zernike.csv'):
        assert (report.parent / name).stat().st_size


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    with tempfile.TemporaryDirectory() as tmp:
        with subprocess.Popen([Path(sys.argv[1]).resolve()]) as process:
            try:
                exercise(process, Path(tmp))
            finally:
                process.terminate()
