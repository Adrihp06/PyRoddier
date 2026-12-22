# PyRoddier 2.0.1

**Análisis del frente de onda de un telescopio a partir de dos imágenes FITS.** PyRoddier aplica el test de Roddier a una toma intrafocal y otra extrafocal. Permite examinar el mapa de diferencia de camino óptico (OPD), los 22 coeficientes de Zernike, el interferograma y la función de dispersión puntual (PSF).

**Autor: Adrián Hernández Padrón** · [Licencia MIT](LICENSE) · [Cómo citar](CITATION.cff) · [Memoria técnica en PDF](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.0/Memoria-PyRoddier-2.0.pdf)

![PyRoddier 2.0.1 con la pareja 0033/0017 del T150: frente de onda, interferograma, PSF y coeficientes activos](docs/resultados/Frente-2.0.1.png)

## Descargar e instalar

El cálculo se realiza en tu equipo. Los instaladores incluyen el motor científico: **no necesitas instalar Python, Wine ni WinRoddier**.

| Sistema | Instalador de la versión 2.0.1 | Primer paso |
|---|---|---|
| Windows x64 | [Descargar .exe](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.1/PyRoddier_2.0.1_x64-setup.exe) | Ejecuta el instalador y abre PyRoddier desde Inicio. |
| Linux x86-64 · Debian 13 / Ubuntu 24.04 | [Descargar .deb](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.1/PyRoddier_2.0.1_amd64.deb) | En la carpeta de descarga: `sudo apt install ./PyRoddier_2.0.1_amd64.deb`. |
| macOS · Apple Silicon | [Descargar .dmg](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.1/PyRoddier_2.0.1_aarch64.dmg) | Abre la imagen de disco y arrastra PyRoddier a Aplicaciones. |

[Todos los archivos de la versión](https://github.com/Adrihp06/PyRoddier/releases/tag/v2.0.1) · [Sumas SHA-256](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.1/SHA256SUMS.txt) · [Requisitos y compilación](desktop/README.md)

Los instaladores no tienen firma comercial ni notarización de Apple. Windows o macOS pueden mostrar un aviso o bloquear la apertura. Los archivos «Source code» de GitHub son para desarrollo, no instaladores.

## Primera medición con datos del T150

1. Descarga los FITS originales [Intrafocal-0033R.fit](https://raw.githubusercontent.com/Adrihp06/PyRoddier/v2.0.1/images/Intrafocal-0033R.fit) y [Extrafocal-0017R.fit](https://raw.githubusercontent.com/Adrihp06/PyRoddier/v2.0.1/images/Extrafocal-0017R.fit).
2. En **Tomas**, abre cada archivo en su panel. No recortes ni gires las imágenes: el programa orienta la extrafocal.
3. Selecciona **T150**: apertura 1500 mm, focal 12 000 mm, píxel físico 13,5 µm, binning 1×1 y longitud de onda de referencia 555 nm. Pulsa **Reconstruir frente**.
4. Con los modos iniciales deben aparecer **23 301 puntos, RMS 353,45 nm, pico a valle 2201,47 nm y pico PSF/ideal 6,00 %**. Pulsa sobre una imagen para ampliarla.
5. En **Zernike**, activa o excluye términos y el residuo. Pulsa **Volver al frente de onda** o `Esc` para ver las imágenes con la selección actual. **Exportar resultados** guarda matrices NPZ, metadatos JSON, imágenes PNG y, si hay descomposición modal, un CSV.

![Preparación de las dos tomas y perfil T150](docs/resultados/Tomas.png)

### Qué significa la PSF que se muestra

La vista inicial **PSF WinRoddier (+Z4)** suma el desenfoque ajustado a la fase de difracción, incluso si Z4 ya está activo. No modifica el OPD, el RMS ni el interferograma. Desmarca la opción para estudiar únicamente el frente seleccionado. **PSF ideal** usa la misma máscara con fase nula. El cociente entre picos muestreados no es una medición experimental del Strehl.

El interferograma inicial usa ocho franjas verticales y dos haces de igual intensidad. Para realizar mediciones usa las matrices de la exportación, no los colores del PNG. [Convenciones de imagen y comparación visual](docs/optica.md).

## Comparación con WinRoddier 3.0

Se contrastó el motor empaquetado para Linux con el programa original bajo Wine. El motor de PyRoddier solo recibió los FITS y los parámetros del instrumento. Se verificaron **14 casos, 307 414 puntos de pupila y 308 coeficientes** sin interpolar los mapas ni ajustar su amplitud.

| Magnitud | Mayor diferencia observada |
|---|---:|
| RMS | 0,000612 nm o menos |
| Pico a valle | 0,005531 nm o menos |
| OPD en un punto | 0,008192 nm o menos |
| Coeficientes Z2–Z22 | 0,004172 nm o menos |
| PSF, error puntual respecto al pico original | 0,001631 % o menos |
| Interferograma, escala 0–1 | 0,00004048 o menos |

En las dos parejas temporales del T150 la PSF aberrada coincide píxel a píxel a tamaño nativo. En el conjunto completo difieren 50 de 475 756 píxeles, como máximo un nivel por canal de 255. Los datos incluyen nueve parejas sintéticas, dos parejas temporales del T150, dos cruces de las mismas exposiciones y un ejemplo oficial. **No son 14 observaciones independientes.** La comparación mide compatibilidad de software, no exactitud física universal.

[Protocolo y límites](docs/paridad-2.md) · [Resultados por caso](docs/resultados/v2/Compatibilidad.csv) · [Los 308 coeficientes](docs/resultados/v2/Modos.csv) · [Excel](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.0/WinRoddier-3-vs-PyRoddier-2.xlsx) · [Datos de validación](https://github.com/Adrihp06/PyRoddier/releases/download/v2.0.0/Validacion-2.0.zip)

## Documentación y desarrollo

- [Memoria técnica](docs/memoria.md): de la adquisición y extracción de la pupila a la inversión, el filtrado y la exportación.
- [Motor científico](docs/motor.md) y [referencia WinRoddier](docs/winroddier.md): métodos, diferencias entre motores y reproducción de los ensayos.
- [Guía de escritorio](desktop/README.md): compilación de Tauri 2, React y TypeScript, sesión local Python y aceleración C++20. La interfaz Qt se mantiene desde el código fuente para los motores alternativos.
- [Propuestas para la versión 2.1](docs/plan-2.1.md) y [seguimiento de incidencias](https://github.com/Adrihp06/PyRoddier/issues).

Para ejecutar las pruebas desde la raíz con [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen --extra dev --python 3.12
uv run --frozen --extra dev python -m pytest -q
```

La prueba completa del T150 requiere compilar antes el acelerador con `uv run --frozen --extra dev python desktop/build_engine.py --native-only`. En Linux sin pantalla, usa `QT_QPA_PLATFORM=offscreen`.

## Autoría y origen académico

**Adrián Hernández Padrón** desarrolló PyRoddier a partir de su [TFM de Astrofísica](docs/TFM_Astrofisica.pdf) en la Universidad de Granada, en colaboración con el Instituto de Astrofísica de Andalucía (IAA-CSIC). El TFM y su [presentación](docs/Presentacion_PyRoddier.pdf) documentan el origen del proyecto, no la implementación numérica actual. Para citar resultados indica la versión, el motor, la selección de modos y la procedencia de las observaciones.

El programa [WinRoddier](https://www.astrosurf.com/tests/roddier/projet.html) es una referencia externa y no se redistribuye con PyRoddier.
