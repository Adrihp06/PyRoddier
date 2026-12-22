# PyRoddier 2.0 frente a WinRoddier 3.0

Adrián Hernández Padrón · [Tabla de resultados](resultados/v2/Compatibilidad.csv) · [308 coeficientes](resultados/v2/Modos.csv)

**Referencia:** WinRoddier 3.0 original bajo Wine, extracción automática, fuente en el infinito, 555 nm y selección inicial. **Candidato:** el ejecutable científico extraído del paquete Linux 2.0.0. Cada proceso candidato recibe únicamente los dos FITS y los parámetros del instrumento. Se comparan sus exportaciones, no una segunda ejecución del mismo algoritmo Python. La prueba de Qt es un control de integración aparte y no cuenta como referencia externa.

## Casos y resultados

| Máximo observado | 9 parejas sintéticas nuevas | 5 casos previos |
|---|---:|---:|
| Puntos de pupila comparados en total | 198 588 | 108 826 |
| Diferencia de RMS (nm) | 0,00001125 | 0,00061111 |
| Diferencia de pico a valle (nm) | 0,00010271 | 0,00553028 |
| RMSE del mapa OPD (nm) | 0,00004637 | 0,00174963 |
| Diferencia puntual del OPD (nm) | 0,00030856 | 0,00819167 |
| Diferencia absoluta Z2 a Z22 (nm) | 0,00006927 | 0,00417171 |
| Error puntual de PSF / pico original | 6,435 × 10⁻⁷ | 1,631 × 10⁻⁵ |
| Error puntual de PSF ideal / pico ideal | 1,700 × 10⁻⁷ | 2,681 × 10⁻²⁰ |
| Diferencia de interferograma (escala 0–1) | 0,000001203 | 0,00004048 |
| Píxeles RGB distintos de la PSF aberrada | 1 de 294 772 | 49 de 180 984 |

Los casos 0–8 son nueve ensayos nuevos definidos en `docs/validate_desktop.py`, no observaciones adicionales. Se generaron dos anillos de intensidad por caso con posición y radio distintos, gradientes y ruido reproducible. Se varían el tamaño del sensor (128 × 128 a 512 × 512, incluido uno rectangular de 321 × 257), el radio nominal (29 a 145 px), la obstrucción (0 a 48 %), la relación de flujo y el instrumento (200/2000 mm, 9 µm o 900/7200 mm, 15 µm). No se ajustó el motor a estos resultados. No representan propagación física de un frente conocido. Los cinco casos previos son las dos parejas del T150, dos cruces de esas mismas cuatro tomas y el ejemplo oficial. En este último se vuelven a escribir las matrices originales en FITS válidos porque las cabeceras contienen caracteres de control. Esto no valida la lectura directa de las cabeceras defectuosas.

Se exige la misma malla en coordenadas normalizadas, tolerancia absoluta 10⁻¹⁰ radios, sin desplazar, interpolar ni reescalar el OPD. Se contrastan las matrices de PSF real e ideal y el interferograma dentro de la máscara. Para la comparación visual de la PSF se emplea el recorte nativo del original sin marco, no una captura redimensionada. En 11 casos los colores coinciden exactamente. En los otros tres la diferencia máxima es un nivel por canal de 255. No se afirma identidad de la interfaz ni de la paleta del mapa OPD. El pistón Z1 se informa aparte; el error relativo usa el valor absoluto del coeficiente de referencia y se deja vacío si es cero.

**Alcance:** la coincidencia es numérica y acotada a estos casos. No se han certificado todas las cámaras, opciones de WinRoddier, longitudes de onda, saturación, pupilas cortadas o múltiples estrellas. El motor iterativo limita la FFT del sensor a 4096 por eje y la ventana local a 1024. La PSF compatible está limitada a una FFT de 2048. Para ampliar la validación hacen falta parejas reales inéditas y su ficha de adquisición. La compatibilidad con el original no demuestra la exactitud física del test.

## Repetición

Desde la raíz, en Linux con las dependencias de desarrollo y Wine configurado:

```sh
python desktop/build_engine.py
python -m docs.validate_desktop desktop/src-tauri/engine/pyroddier-engine DIRECTORIO_NUEVO SALIDA --wine-exe /ruta/WinRoddier3Pro.exe
```

El comando genera las nueve parejas, ejecuta WinRoddier y compara los dos OPD de referencia y su tabla de modos con el resultado del candidato (el OPD completo se usa para comprobar la coherencia de la referencia). No sobrescribe resultados del original. Sin `--wine-exe` se reutilizan `Paridad20/N/{front.opd,full.opd,coefficients.txt}`. Para las columnas focales se necesitan además las capturas locales `Paridad20/N/focal/` según [óptica](optica.md), más `psf_screen.png` sin marco; si no existen, esas columnas quedan vacías, no a cero. La captura bajo Wine es un paso externo al comparador.

`--examples DIRECTORIO_FITS_OFICIALES` añade los cinco casos anteriores con las referencias en `Entrega-Roddier/datos/CASO/A` y las capturas en `Optica/CASO`. El ejecutable de WinRoddier no se redistribuye.
