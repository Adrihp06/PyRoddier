# Qué frente usa WinRoddier 3.0 para formar cada imagen

Adrián Hernández Padrón · PyRoddier 1.1.0

La PSF y el interferograma no parten de la misma fase. Se ejecutó el programa original bajo Wine y se leyeron sus matrices **antes de aplicar una paleta o convertirlas en imágenes**. Se cotejó además el OPD exportado en cada ejecución con el del estudio de reconstrucción, byte a byte. El ejecutable de terceros no se incluye aquí.

## Interferograma

Sea W el OPD seleccionado en ondas; u la coordenada horizontal en píxeles desde el centro subpíxel; d el diámetro de la pupila en píxeles. Con la opción predeterminada de ocho franjas verticales y dos haces de igual intensidad, I = (1 + cos(2π(W − 8u/d)))/2. El signo no se determina con una pupila plana: hace falta un frente no simétrico. En 0033/0017, usando la propia matriz interna del frente, la diferencia máxima fue 3,56 × 10⁻¹⁵; el signo contrario dio una desviación típica del error de 0,505. El exterior no es una medición: WinRoddier lo rellena con uno y PyRoddier con cero. La comparación usa exclusivamente la máscara válida. Otras intensidades y la orientación horizontal son opciones de simulación, no contrastadas aquí con el original.

## PSF real e ideal

1. Aplicar la selección de modos y el residuo. Para la **PSF WinRoddier** añadir a W el Z4 ajustado, a4 Z4. En 0033/0017, a4 = 36,16637668 nm / 555 nm. Se comprobó también con Z4 ya activo: vuelve a sumarse. Es una convención observada, no una recomendación de reenfoque. No cambia el OPD exportado.
2. En los cinco ensayos se coloca el centro redondeado en (127,127), contando desde cero, y se rellena con ceros una malla de 1024 × 1024. En la pupila se usa exp(2πi(W + a4 Z4)). Para la ideal se sustituye por uno. Se conserva la orientación de filas del sensor.
3. FFT directa en filas y columnas con el redondeo de `legacy_fft.py`. Intensidad bruta = (real² + imaginaria²)/1024⁴. Para h = redondeo(radio), conservar frecuencias −h+1 a h en ambos ejes. El lado mide 204, 200, 200, 198 y 142 píxeles respectivamente. Fuera de estos tamaños, la elección de malla de `reference_optics.py` es una generalización, no una equivalencia probada. Un OPD sin tabla modal no permite recuperar el Z4 ajustado; se ofrece solo la PSF del frente activo.
4. El cociente pico/ideal divide ambos máximos muestreados, no las sumas del recorte. Para pantalla se emplea 10 log10(I/Iideal,máx), entre −50 y 0 dB. La paleta es de PyRoddier. No se afirma identidad de colores ni de interpolación gráfica. El NPZ de Desktop conserva las dos matrices originales de cálculo en escala lineal (`psf_wr`, `psf_ideal_wr`).

## Resultados desde los FITS

Máximo de |Py − WR| en **todos** los píxeles del recorte, dividido por el pico de WR, no por el valor local. Última columna: error absoluto máximo del interferograma en la pupila. Sin recentrado por correlación, interpolación ni ajuste empírico de escala.

| Pareja | Pico WR / ideal | Error PSF / pico | Error interferograma |
|---|---:|---:|---:|
| 0027/0012 | 5,162 % | 1,596 × 10⁻⁷ | 5,309 × 10⁻⁷ |
| 0033/0017 | 6,001 % | 1,422 × 10⁻⁷ | 3,466 × 10⁻⁷ |
| 0027/0017, cruce | 1,722 % | 1,307 × 10⁻⁵ | 2,898 × 10⁻⁵ |
| 0033/0012, cruce | 0,674 % | 1,631 × 10⁻⁵ | 4,048 × 10⁻⁵ |
| Ejemplo oficial | 85,867 % | 6,219 × 10⁻²¹ | 9,415 × 10⁻¹⁴ |

Al sustituir la reconstrucción propia por el OPD y los coeficientes del original, la diferencia máxima de PSF baja a 1,65 × 10⁻¹⁷ del pico; la del interferograma a 8,72 × 10⁻¹³. La PSF ideal, que depende solo de la máscara, difiere menos de 3 × 10⁻²⁰ de su pico en ambas rutas. Estas cifras miden compatibilidad de software en seis exposiciones, no exactitud física ni validación ciega.

[Datos y RMSE](resultados/Optica.csv) · [Comparador](compare_focal.py) · [Pruebas independientes](../tests/core/test_reference_optics.py)

Para repetir el contraste completo con copias locales: `python -m docs.compare_focal ENTREGA CAPTURAS EJEMPLOS Optica.csv`. Se requieren los tríos `ENTREGA/datos/CASO/A/{front.opd,full.opd,coefficients.txt}`, los FITS de ejemplo y `CAPTURAS/CASO/{original.opd,front.npz,inter.npz,psf1.npz,psf2.npz}` descritos en el comparador. Las capturas internas no se recrean desde el CSV. Sin el programa externo se puede ejecutar la regresión T150 con `python desktop/build_engine.py --native-only` y `python -m pytest tests/core/test_reference_optics.py`.
