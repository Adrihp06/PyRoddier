# Frente de onda: original y cálculo independiente

Para la última revisión (extracción Auto 16×16, controles, fórmulas, auditoría y límites), véase [Guía científica del motor](motor.md). Las comparaciones Fourier de esta página se refieren al método radial.

**WinRoddier 3.0** es el ejecutable de Windows. **PyRoddier** es esta aplicación Python/Qt. Hay cuatro opciones en «Test de Roddier → Motor» (Wine solo en Linux desde fuentes):

- **WinRoddier 3.0 · Wine**: utiliza el ejecutable original como motor externo en Linux, sin instalar Windows. Lee los FITS originales, no los recortes de PyRoddier. No es una reimplementación autónoma. La opción se ofrece al ejecutar desde el código fuente en Linux.
- **Fourier iterativo · Python**: tres ciclos independientes del ejecutable. «Comparar Zernike con WinRoddier…» abre el TXT de la misma pareja y muestra diferencias en nm y porcentajes para los 22 modos. Los resultados nuevos están en [la guía](motor.md); las tablas radiales posteriores corresponden al motor anterior.
- **Fourier · experimental**: cálculo independiente con 22 modos anulares y un residuo, sin ejecutable externo. La forma y la amplitud se validan por separado. No sustituir la referencia por este resultado si se necesita la misma medición.
- **Modal · Noll**: inversión lineal ponderada, con la convención del camino óptico de la simulación geométrica, sin filtrado salvo pistón. [Pruebas del modelo físico](validacion.md). Los índices y signos no son directamente comparables con los de WinRoddier.

## Abrir una medición sin Wine

En cualquier plataforma con la aplicación instalada: **Abrir OPD** o `python -m src.main /ruta/front.opd`. Para disponer de filtros interactivos, mantener juntos `front.opd` (selección por defecto), `full.opd` (todos salvo pistón) y `coefficients.txt` (22 filas en nm RMS). Sin los otros dos archivos, se muestra el OPD medido sin fabricar una descomposición. La exportación de resultados guarda las imágenes, el mapa y la máscara en NPZ, los parámetros y, cuando proceda, los tres archivos originales.

## Calcular con el original en Linux

Instalar las dependencias del proyecto (`uv sync --frozen --extra dev`), Wine con compatibilidad Win32, Xvfb y xdotool. Probado con Wine 11.0 WoW64 x86-64, interfaz francesa original y fuentes Liberation. El usuario debe disponer de una copia de [WinRoddier 3.0](https://www.astrosurf.com/tests/roddier/projet.html). No se distribuye el ejecutable ni se descarga al arrancar. Se comprueba su SHA-256 antes de ejecutarlo: `e7482c3fc4f86e62bae3b70acdfac821d4c244fb43424fd8cc8820bee80fa4c5`.

```sh
export WINRODDIER_EXE=/ruta/WinRoddier3Pro.exe
uv run --frozen python -m src.main
```

Con la variable definida se preselecciona Wine. Si no está definida, elegir el motor y seleccionar el archivo. Usar FITS originales de una estrella a infinito, distancia focal y apertura en mm, píxel físico en µm y binning cuadrado. La referencia usa el paso efectivo, los radios y umbrales automáticos del original, desenfoque calculado, 555 nm y filtros predeterminados. La PSF y el interferograma de la vista son simulaciones locales de PyRoddier. La equivalencia de archivos se refiere a los coeficientes y los OPD, no a estas vistas.

También se puede ejecutar por consola; `--pitch` ya incluye el binning. Los destinos deben estar vacíos:

```sh
for pair in 0027-0012 0033-0017; do
  uv run --frozen python -m src.core.wine_reference "$WINRODDIER_EXE" \
    "images/Intrafocal-${pair%-*}R.fit" "images/Extrafocal-${pair#*-}R.fit" \
    "$HOME/referencias/$pair" --diameter 1500 --focal 12000 --pitch 13.5
done
uv run --frozen python -m docs.compare_opd "$HOME/referencias"
```

La última orden crea `comparacion.png` y una tabla `comparacion_modos.csv` por pareja. Los resultados de observaciones deben conservarse fuera del repositorio.

El controlador utiliza un servidor X privado, un prefijo de Wine temporal y una secuencia de controles para esta versión concreta. **Wine no es una barrera de seguridad**: ejecutar solo la copia de confianza. Cambios de idiomas, diálogos, fuentes o tiempos de carga pueden interrumpir la automatización. Se comprueba la malla, el diámetro y la coherencia de los filtros antes de aceptar los archivos; no hay sustitución silenciosa por otro motor. No se garantiza el funcionamiento con otros tamaños de imagen o instrumentos. En esta máquina el proceso externo tardó del orden de 90–110 s por par y llegó a ocupar alrededor de 1 GiB. Abrir la exportación evita repetirlo.

## Verificación con FITS del T150

Apertura 1500 mm, focal 12000 mm, píxel 13,5 µm, binning 1×1. Parejas según el material del TFM, sin presuponer correspondencia con los mapas numerados de la memoria. Se ejecutó WinRoddier manualmente bajo Wine y se repitió con el controlador. Los dos OPD y los 22 coeficientes coincidieron byte por byte en cada par. Las cifras siguientes se calculan sobre las muestras, no sobre los colores de una captura.

| Intra / extra | Radios intra / extra (px) | d (mm) | Puntos OPD | RMS original (nm) | PV original (nm) | RMS sin pistón, demás activos (nm) |
|---|---:|---:|---:|---:|---:|---:|
| 0027 / 0012 | 102 / 99 | 21,708 | 25 683 | 338,7387 | 2140,9018 | 665,5876 |
| 0033 / 0017 | 100 / 95 | 21,060 | 23 301 | 353,4545 | 2201,4654 | 414,4317 |

**Selección observada**: no se incluyen Z1–4, Z7–8 ni Z16–17. Se mantienen los órdenes superiores. El TXT contiene también los coeficientes desactivados. En la base de Mahajan se ortonormalizan los monomios radiales con los momentos continuos del anillo y se ordenan coseno antes de seno. El eje y crece hacia arriba. Para la lectura de la pareja de OPD se infiere la obstrucción de la contribución radial de Z4 en la diferencia entre ambos mapas. El residuo conserva las muestras no explicadas por los 22 modos. Reaplicar la selección reprodujo cada punto del OPD por defecto con error máximo inferior a 10⁻⁸ nm. Esto valida la lectura, la geometría y los filtros, **no** que se pueda inferir ese frente de onda sin el programa original.

### Motor Fourier independiente · revisión de la normalización

El denominador del cociente de intensidades se acotaba por la media del anillo. Los bordes desenfocados deprimen esa media. Ahora se acota por la media de los máximos suavizados de cada imagen, medidos por separado tras igualar el flujo. Es una heurística experimental seleccionada usando las dos parejas iniciales, no una fórmula atribuida al original. No se multiplican los OPD por un factor ajustado. Se conserva el umbral 0,5 y se mantienen las pruebas con pupilas sintéticas.

| Par | RMS original (nm) | RMS Fourier revisado (nm) | RMSE común (nm) | Correlación |
|---|---:|---:|---:|---:|
| 0027 / 0012 | 338,74 | 385,29 | 71,94 | 0,9829 |
| 0033 / 0017 | 353,45 | 397,22 | 58,34 | 0,9875 |
| 0027 / 0017 (cruce) | 282,63 | 395,30 | 236,35 | 0,7956 |
| 0033 / 0012 (cruce) | 412,35 | 381,41 | 117,24 | 0,9670 |
| Ejemplo AstroSurf | 12,45 | 20,92 | 11,69 | 0,8577 |

Los cruces cambian la pareja temporal, no son observaciones independientes. Para el ejemplo se adopta la cabecera intrafocal (200 mm, 2000 mm, 13,6 µm efectivos) porque la extrafocal carece de parámetros completos. Se verifican los bytes de los dos FITS antes de leer sus cabeceras no estándar. El cálculo local rellena el recorte de 250 × 250 con el nivel de cielo de la primera fila.

Con el paquete descomprimido: `python verify_exports.py` en la carpeta de entrega compara cada par de salidas y recalcula las métricas sin dependencias. Desde el proyecto: `python -m docs.validate_pairs RUTA_ENTREGA CARPETA_EJEMPLOS` regenera comparacion.csv. Los ejemplos se obtienen del sitio oficial. Solo las dos primeras filas comparan una ejecución manual con una automatizada. Las otras tres prueban repetibilidad entre ejecuciones automatizadas. Ninguna identidad de archivos prueba la exactitud física del motor.

### Diagnóstico histórico · antes de la revisión

Se estiman por separado el fondo, el centro y los bordes de cada recorte. Tras alinear e igualar el flujo se calcula la diferencia dividida por la suma regularizada. El flujo de la franja exterior se proyecta al borde de la pupila. Se resuelve el laplaciano discreto en el anillo con cinco pasos de gradiente conjugado y precondicionador FFT, luego se ajustan modos anulares y se conserva el residuo. No se han aplicado un factor empírico de escala, una rotación buscada por correlación ni correcciones por pareja. No se implementa el bucle opcional de compensación geométrica y fotométrica de WinRoddier.

| Par | RMS Fourier (nm) | Cobertura del OPD | Correlación de Pearson | Error RMS frente al OPD (nm) |
|---|---:|---:|---:|---:|
| 0027 / 0012 | 533,70 | 92,08 % | 0,9845 | 184,19 |
| 0033 / 0017 | 576,61 | 94,32 % | 0,9823 | 190,35 |

RMS de cada mapa sobre su propia máscara; error y correlación sobre la intersección, interpolando en coordenadas normalizadas del OPD. La semejanza de forma **no** implica igualdad de amplitud. Para investigar la diferencia, comparar las máscaras y la señal intermedia antes de modificar la escala. No usar el modo experimental para decidir ajustes del espejo.

### Diagnóstico de la discrepancia antes de la revisión

La correlación no mide la amplitud. Al calcular la desviación estándar en los mismos puntos, con los mismos modos excluidos, se obtiene:

| Par | WinRoddier (nm) | Fourier (nm) | Varianza de la diferencia explicada por Z5, Z6, Z9 y Z10 |
|---|---:|---:|---:|
| 0027 / 0012 | 347,75 | 516,09 | 89,95 % |
| 0033 / 0017 | 361,66 | 533,09 | 92,21 % |

La última columna es una proyección por mínimos cuadrados de la diferencia sobre pistón, astigmatismo y trébol en la intersección. Se calcula como 1 − varianza residual / varianza inicial. No se usa para corregir los mapas. Localiza el exceso, pero no identifica por sí sola el paso responsable. Suprimir el aporte exterior al borde de la pupila reduce el RMS del modelo, pero empeora la correlación a 0,68 y 0,78. No es una corrección válida.

### Interferograma y PSF

El interferograma combina dos haces coherentes: I = (1 + R + 2√R cos(2π(W + f u/D))) / (1 + √R)², con W en ondas, R intensidad relativa, u coordenada horizontal o vertical y f franjas por diámetro multiplicadas por el factor de frecuencia. Cuatro franjas se refieren a la portadora de un frente plano, no al número de máximos de un frente aberrado.

La PSF local es monocromática, sin seeing ni ponderación de amplitud dentro de la máscara. Se usa la intensidad de Fraunhofer de la pupila con fase 2πW. En los dos pares se rellena con ceros hasta cuatro veces el lado y se representa en λ/D, con escala fija de −50 a 0 dB respecto al pico de la misma pupila plana. El pico activo es el máximo muestreado en todo el plano, no solo el recorte visible; no es una medición directa del Strehl del instrumento. «PSF ideal» no modifica los modos. La exportación guarda psf.png y psf_ideal.png. Se verifican difracción circular y anular, desplazamiento por inclinación, energía y franjas en tests/core/test_focal_plane.py. No se ha demostrado identidad con las simulaciones gráficas de WinRoddier.

En Configuración, selecciona el perfil predeterminado y pulsa Aceptar. Para conservar cambios en los campos, usa «Guardar perfil como…» antes de aceptar. También se puede guardar desde el test. T150 es una plantilla con los valores de esta comparación, sin diámetro inventado del secundario. La obstrucción se infiere de los datos.

### Rendimiento local

Mediana de tres procesos nuevos, Qt sin pantalla, Python 3.12 y las dependencias fijadas del proyecto, un hilo BLAS, con el par 0033/0017. Frente a `6dbccee`, el pico de RSS al cargar ambos FITS pasó de 350,8 a 125,8 MiB; con la ventana de resultados del motor local pasó de 368,3 a 211,3 MiB. El tiempo acumulado hasta mostrar resultados pasó de 1,12 a 0,72 s. No incluye Wine ni es una comparación Python/Rust. Se conserva el formato de sensor hasta el recorte, se calculan momentos por bloques, se pinta solo la región visible y se difieren importaciones pesadas.
