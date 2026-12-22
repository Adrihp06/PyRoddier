# PyRoddier Desktop 2.0.1

[Validación del paquete 2.0.0 frente a WinRoddier 3.0](../docs/paridad-2.md).

Adrián Hernández Padrón · MIT · [Descargas](https://github.com/Adrihp06/PyRoddier/releases/tag/v2.0.1)

Usa el instalador de tu sistema, no el ZIP automático «Source code». Verifica su SHA-256 frente a `SHA256SUMS.txt`. Los instaladores no cuentan con firma comercial ni notarización de Apple.

- **Linux x86-64**: Debian 13 o Ubuntu 24.04 con GTK 3 y WebKitGTK 4.1. Desde la carpeta descargada: `sudo apt install ./PyRoddier_2.0.1_amd64.deb`. Abre PyRoddier desde el menú o ejecuta `pyroddier`. Para desinstalar: `sudo apt remove py-roddier`.
- **Windows x64**: el instalador NSIS usa WebView2. Abre el `.exe` y después PyRoddier desde Inicio.
- **macOS Apple Silicon**: en el `.dmg`, arrastra PyRoddier a Aplicaciones. La política de seguridad del equipo puede impedir abrir una aplicación sin notarizar.

Para comprobar el archivo descargado, compara su huella con la línea correspondiente de [SHA256SUMS.txt](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.1/SHA256SUMS.txt). En PowerShell usa `Get-FileHash .\PyRoddier_2.0.1_x64-setup.exe -Algorithm SHA256`; en Linux, `sha256sum PyRoddier_2.0.1_amd64.deb`; en macOS, `shasum -a 256 PyRoddier_2.0.1_aarch64.dmg`.

## Primera medición

En **Tomas**, abre `images/Intrafocal-0033R.fit` y `images/Extrafocal-0017R.fit` desde el repositorio. Usa las imágenes originales, sin rotarlas. Con T150 (1500 mm, 12000 mm, 13,5 µm, 1×1, 555 nm), pulsa **Reconstruir frente**. El resultado esperado con la selección inicial es 23 301 puntos, RMS 353,45 nm, PV 2201,47 nm y pico PSF/ideal 6,00 %. Haz clic en una imagen para ampliarla. El tema oscuro es inicial; la preferencia se guarda en el equipo.

**PSF WinRoddier (+Z4)** añade el desenfoque ajustado exclusivamente a la fase de difracción, incluso si Z4 está activo. Desactiva esa casilla para estudiar solo el frente seleccionado. **PSF ideal** muestra la misma pupila plana. El interferograma usa por defecto ocho franjas e intensidad relativa uno. [Convenciones y comparación numérica](../docs/optica.md).

El botón de exportación crea una carpeta con PNG, JSON, NPZ y, si hay modos, CSV. Abre `front.opd` junto a `full.opd` y `coefficients.txt` para cargar una referencia completa. Un OPD aislado solo contiene el mapa. Desktop utiliza el motor de Fourier iterativo; Qt conserva los demás motores y el acceso opcional a una instalación externa de WinRoddier en Linux. Ambos se pueden usar desde el código fuente. No se distribuye WinRoddier.

## Compilar

Desde la raíz, instala `uv`, Node 24, Rust estable, un compilador C++20 y los [prerrequisitos de Tauri 2](https://v2.tauri.app/start/prerequisites/). En Windows usa la consola de desarrollo x64 de Visual Studio. Mantén el entorno en `.venv`.

```sh
uv sync --frozen --extra dev --python 3.12
uv run --frozen --extra dev --with pyinstaller python desktop/build_engine.py
python3 desktop/check_engine.py desktop/src-tauri/engine
cd desktop
npm ci
npm run tauri dev
```

En Windows usa `python` en lugar de `python3`. Para generar el instalador, desde `desktop`, ejecuta `npm run tauri build -- --features custom-protocol --config src-tauri/tauri.bundle.conf.json --bundles deb` (sustituye `deb` por `nsis` o `dmg` según el sistema). El parámetro `--features custom-protocol` es imprescindible para que el lanzador use el ejecutable empaquetado y no busque el intérprete de desarrollo. El motor se incluye como recurso local; no es necesario instalar Python en el equipo de destino. No distribuyas un motor compilado con `--local`. El comando `--native-only` construye solo el acelerador para desarrollo. Para Qt: `uv run --frozen python -m src.main` desde la raíz.
