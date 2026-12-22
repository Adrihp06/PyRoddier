# PyRoddier · Guía científica y auditoría del motor

## 1. Qué se puede afirmar

Hay cuatro rutas: WinRoddier mediante Wine (referencia), Fourier iterativo (reconstrucción Python desde los FITS), Fourier experimental (método anterior, sección 4) y Modal (modelo lineal). Las secciones 4 y 7 conservan la comparación anterior, no describen el nuevo motor.

### Fourier iterativo · comparación de Zernike

En Resultados, «Comparar Zernike con WinRoddier…» recibe el TXT original. Comparar la misma pareja y configuración. El TXT no identifica la observación. El cuadro muestra los coeficientes antes de filtrar: Δ = Py − WR, |Δ| y 100 |Δ| / |WR|. Con WR nulo el porcentaje no existe; cerca de cero priorizar nm. El pistón Z1 depende del origen de fase. El filtro original conserva 14 modos (Z5–6, Z9–15, Z18–22) más el residuo. Este último no es otro coeficiente.

| Caso | Máx. absoluto Z2–22 (nm) | Modo | Máx. activos (nm) | RMSE OPD (nm) |
| --- | ---: | --- | ---: | ---: |
| 0027/0012 | 8,670e−7 | Z7 | 6,457e−7 | 1,611e−5 |
| 0033/0017 | 6,236e−8 | Z22 | 6,236e−8 | 2,933e−6 |
| 0027/0017 cruzada | 0,001889 | Z2 | 0,000502 | 0,001166 |
| 0033/0012 cruzada | 0,004172 | Z3 | 0,001317 | 0,001750 |
| Ejemplo oficial | 1,159e−12 | Z22 | 1,159e−12 | 1,350e−11 |

Reproducir con `python -m docs.compare_iterative ~/PyRoddier-local/Entrega-Roddier /tmp/wr-original ~/PyRoddier-local/Zernike`. El cálculo no recibe los OPD ni los coeficientes. El cotejo comprueba después las coordenadas normalizadas de 108 826 puntos (tolerancia absoluta 10⁻¹⁰ radios), sin interpolar ni restar un offset. Produce Resumen, Zernike y Frecuencias en CSV. Son seis tomas, no cinco observaciones independientes.

### Algoritmo reconstruido

1. `src/core/iterative.py` recibe fotogramas completos sin girar. Mide los niveles en el sensor, gira la extrafocal, centra por cuerdas y remuestrea bilinealmente redondeando ADU. Usa d = (redondear(Ri) + redondear(Re)) p F/D en mm, redondeado a 0,001 mm. La FFT conserva la potencia de dos que cubre el sensor (128–4096); la zona de cálculo de la pupila se limita a 1024 píxeles de lado.
2. En cada uno de tres ciclos mide de nuevo la unión de ambas máscaras por umbral, su centro, radio r y obstrucción según la sección 3. La señal es (intra − extra)/(intra + extra), cero fuera de la unión o si la suma es cero. No se aplica el denominador fotométrico del motor anterior.
3. En unidades de nm, con R = D/2, sean cᵢ = −F(F−d)/(dR²) y cₑ = F(F+d)/(dR²). Se anula DC, se divide el espectro por r²(kx²+ky²) y se invierte. Se recalcula la curvatura por dos diferencias centradas sucesivas, multiplicando por r², y se repone la señal medida en la unión. Se conserva el paso que detecta el primer mínimo local estricto del error en la unión, con límite de seguridad de 20. La contribución en nm es la inversa multiplicada por (N/2π)²/cᵢ.
4. `src/core/legacy_fft.py` reproduce la precisión mixta observada: ángulo, raíces y operandos de las mariposas en simple, sumas finales de fila en doble. No basta elegir complex64. Cambiar redondeos puede cambiar el paso de parada. Las capturas internas permitieron comprobar iteraciones concretas, no todos los estados del programa.
5. Tras los dos primeros ciclos, derivar la contribución del ciclo en coordenadas normalizadas, con diferencias unilaterales en los bordes. Para cada imagen interpolar en la posición desplazada por c veces su radio y el gradiente; multiplicar por 1 + c tr(H) + c² det(H), con H el hessiano. Se acumulan los tres frentes y se ajustan por mínimos cuadrados 22 modos anulares en la unión final limitada al anillo. Se conserva el residuo.

### Evidencias y límites

- **Observado:** pantallas de WinRoddier, FITS y exportaciones TXT/OPD. La exportación numérica tiene prioridad sobre la paleta o el redondeo de una captura.
- **Reconstruido:** operaciones identificadas en el ejecutable y expresadas de nuevo como algoritmos NumPy. No se dispone del proyecto Delphi ni de sus símbolos completos. Una coincidencia de pantalla no demuestra igualdad de todos los píxeles internos.
- **Propio:** decisiones explícitas de PyRoddier. En particular, el umbral automático heredado no convierte todo el motor Fourier en WinRoddier.
- **Pendiente:** explicar diferencias residuales, comprobar otras configuraciones, tamaños de sensor y observaciones nuevas. No se ha establecido una verdad física independiente para los FITS reales.

## 2. Contrato de entrada y recorridos

`src/gui/main_window.py` carga el HDU primario FITS 2D por Astropy. `src/common/utils.py` conserva el tipo nativo en el visor. Se trabaja con las intensidades leídas, no con el brillo ni el contraste aplicados en pantalla. El visor gira la extrafocal 180° una vez. Modal y Fourier experimental reciben esa extrafocal girada; para Fourier iterativo se restaura antes la orientación del sensor. El externo recibe las dos rutas originales: no hay que guardar una segunda imagen girada para Wine.

`src/gui/dialogs/roddiertest.py` centra los recortes de 250 × 250 mediante el centro de masa calculado por bloques, con descarte de intensidades bajas. Recorta alrededor de coordenadas enteras y rellena con ceros si falta imagen. Un recorte truncado no recupera señal: revisar la vista antes de calcular. La reducción 16×16, a diferencia del ajuste de contorno, se hace antes del recorte, sobre los datos completos en orientación del sensor.

`src/gui/workers.py` selecciona la ruta y valida el binning cuadrado. D y F son diámetro óptico y focal en mm, p es el paso efectivo en mm, λ la referencia en nm. Se multiplica el tamaño físico de píxel en µm por el binning una sola vez y se divide entre 1000 para obtener p. Ejemplo: 6,8 µm y 2×2 equivalen a 13,6 µm y 1×1. No aplicar ambos factores dos veces.

Para un radio exterior R en píxeles, el desenfoque local es d = 2 R p F / D en mm. Es una estimación geométrica, no una lectura del enfocador. Los planos se suponen simétricos; si las tomas no lo son, la interpretación cambia. El perfil del secundario es informativo: la obstrucción se estima de las imágenes o del OPD. El filtro R del T150 no implica un espectro monocromático a 555 nm. Esa longitud de onda es la referencia común de cálculo y representación.

### Perfiles y controles

En Configuración se elige el perfil predeterminado. Guardar perfil como conserva los campos del instrumento en JSON; Aceptar conserva la selección. Los parámetros de análisis y los modos activos no son un perfil de instrumento. Las opciones del motor externo son las originales, no los campos locales deshabilitados.

En Fourier experimental, el campo **Contornos (ADU)** admite tres entradas:

- Vacío: método radial previo. Umbral relativo 0,5 por defecto.
- `auto`: reducción de la toma completa a 16×16, umbral y cuerdas horizontales. No lee OPD, identificadores de pareja ni resultados de Wine.
- `890,3 ; 891,9`: dos intensidades absolutas, intra primero y extra después. Usa la componente conexa mayor y el área rellena. Es una variante de contraste, no equivale a escribir `auto`.

## 3. WinRoddier: qué se ha podido identificar

La versión de referencia es el ejecutable PE32 de WinRoddier 3.0. SHA-256: `e7482c3fc4f86e62bae3b70acdfac821d4c244fb43424fd8cc8820bee80fa4c5`. Las direcciones son virtuales y solo valen para ese fichero. Wine ejecuta el programa; no implementa el algoritmo de óptica. Las notas siguientes describen operaciones, no una copia del código Delphi.

### Umbral y radio exterior

El controlador de Seuil Auto (0x4C7650) y la carga de imágenes (0x4C2CFD) conducen a 0x48EB5C. Con los parámetros originales se forman 16×16 promedios rectangulares. Una imagen de H filas y W columnas utiliza bloques de alto floor(H/16) y ancho floor(W/16), empezando en la esquina inicial. El resto de filas y columnas no forma bloques completos y queda fuera de esta reducción. No se interpola la imagen a otro tamaño.

Para los promedios B, el nivel por defecto es T = (min B + max B)/2. Con porcentaje q sería (1 − q/100) min B + (q/100) max B. La referencia de este estudio utiliza q = 50. La rutina 0x48BDD4 marca píxeles con intensidad mayor o igual a T. El valor interno no es el que resulta de copiar el texto del deslizador: las seis lecturas son compatibles con redondear a pasos del 1 % del rango original. Un ejemplo es la intra 0027: 901,5267 ADU calculados frente a 890,3 visibles.

En 0x48E53C, por cada fila ocupada se consideran los extremos izquierdo L y derecho U. La anchura es w = U − L + 1. El área A = suma de w incluye los huecos interiores. El centro es la media ponderada por w de ((L+U)/2, fila). El radio exterior equivalente es √(A/π). No es el centro ponderado por intensidad ni el radio máximo. La interfaz cuenta desde 1; NumPy desde 0. `src/core/extraction.py` implementa este cálculo para contornos interiores; rechaza el borde cortado en lugar de extrapolar. Con varias estrellas, un píxel aislado puede alargar una cuerda. No se garantiza el resultado en campos múltiples.

| Toma | T calculado (ADU) | T visible | X, Y mostrados | Radio mostrado (px) |
|---|---:|---:|---|---:|
| Intra 0027 | 901,5267 | 890,3 | 1395,1 ; 253,5 | 102 |
| Extra 0012 | 901,2720 | 891,9 | 1396,4 ; 257,0 | 99 |
| Intra 0033 | 1656,4004 | 1686,5 | 548,6 ; 657,0 | 100 |
| Extra 0017 | 1623,5658 | 1591,6 | 554,9 ; 655,7 | 95 |
| Ejemplo intra | 473,5500 | 475,7 | 82,2 ; 83,3 | 70 |
| Ejemplo extra | 471,3200 | 472,7 | 83,6 ; 85,9 | 70 |

### Registro, señal y máscaras

El recorrido observado en 0x4CAF34 prepara matrices cuadradas de lado potencia de dos, con mínimo 128 (0x48AEB0). El recentrado 0x48E73C invoca una interpolación bilineal con redondeo del valor interpolado (0x48BA90), repite el umbral y vuelve a medir el centro. El origen, el recorte previo y cada transformación intermedia importan incluso con idéntico umbral.

La rutina de señal en 0x4CAA40 forma (A − B)/(A + B) cuando el denominador no es cero. A y B denotan los dos búferes en ese punto, no necesariamente los FITS crudos. Si cualquiera de sus dos indicadores vale 1, marca señal válida; fuera de la unión pone cero. Después vuelve a medir cuerdas. En 0x48E64C cuenta posiciones no iluminadas con radio normalizado al cuadrado menor que 0,9 y convierte el área N en una obstrucción relativa √(N/π)/R. También se identifica una categoría 2 para posiciones no iluminadas con 0,9 < r² ≤ 1,15². No confundir 0,9 con un radio lineal. Falta trazar el uso completo de esta categoría en cada paso posterior.

**Consecuencia:** la máscara por FITS, la unión del par y los puntos del OPD exportado son objetos diferentes. Cargar el OPD como máscara de entrada no reproduce el proceso. Las constantes y el cociente observados no prueban por sí solos el orden inicial de A y B, el manejo de fondo o la escala final de la inversa. El cociente directo se utiliza en Fourier iterativo, no en Fourier experimental.

### Ejecución externa y control

`src/core/wine_reference.py` comprueba la huella del ejecutable suministrado, prepara un prefijo temporal de Wine y un servidor X privado, abre las dos rutas, configura el instrumento y automatiza las exportaciones. Es dependiente de versión, idioma, controles y tiempos. Wine no es una frontera de seguridad. No se distribuye el ejecutable ni se ha verificado una autorización para redistribuirlo. Ver [instalación y uso](winroddier.md).

El flujo produce `front.opd` (selección original), `full.opd` (todo salvo pistón) y `coefficients.txt` (22 filas en nm). El diámetro y la coherencia entre mapas se verifican. No se cambia silenciosamente a Fourier si falla Wine. En dos pares se comparó la ejecución manual con la automática; en los demás, dos ejecuciones automáticas. Los 15 cotejos dieron igualdad de bytes. Es una prueba de integración, no una prueba independiente del algoritmo óptico.

## 4. Inversión Fourier propia

`src/core/fourier.py` recibe dos matrices 2D iguales. En el método radial se resta la mediana del borde y se limita a cero la parte negativa. Se suaviza con una gaussiana de σ = max(1, lado menor/32). El centro es el centro geométrico del soporte por encima del umbral relativo al máximo suavizado. El perfil azimutal medio da los radios por interpolación de sus cruces con el umbral relativo a su propio máximo.

En los dos métodos por ADU se estima el hueco interior rellenando la principal componente conectada a cuatro vecinos. La versión manual toma el centro y el radio exterior del disco relleno. Auto los reemplaza por los de las cuerdas. La señal fotométrica se conserva dentro y fuera del contorno para que el desplazamiento del borde no desaparezca. Se resta la mediana del borde y se centra con interpolación lineal sin redondear la intensidad.

Se promedian los dos radios exteriores y los dos interiores por separado. El anillo ideal entre ambos promedios define los puntos de ajuste. Para normalizar cada flujo se añade un margen max(3 px, 0,1 R) a ambos bordes. Sean a y b la intra y la extra girada, cada una dividida por su suma sobre ese soporte. Se usan I = (a+b)/2 y L = (max G(a) + max G(b))/2 con el suavizado gaussiano anterior. La señal local es S = (b−a) / (2 max(I,L)). Es una regularización propia. No es el cociente simple identificado en el original.

Fuera del soporte ampliado se anula la señal. La franja exterior al anillo se acumula en el punto iluminado más próximo. Es una aproximación al flujo de borde, no la máscara de categoría 2 del ejecutable. El término fuente es S p² / (d λ 10⁻⁶), con p y d en mm. El resultado W está en ondas. Invertir el orden de las tomas altera el signo.

### Laplaciano, transformada y estabilidad

`solve_pupil` resuelve −Δ W = fuente en la malla, usando diferencias horizontales y verticales solo si ambos extremos están iluminados. El exterior no se fuerza a W = 0 dentro del operador. La FFT periódica es un precondicionador, no la solución final. La inversa auxiliar se calcula con rfft2 e irfft2 dividiendo por 4(sen²(π fx) + sen²(π fy)), en ciclos por píxel. La componente continua se anula; la inversa recibe explícitamente la forma de la malla. No se multiplica de nuevo por el número de píxeles.

La dirección se actualiza por gradiente conjugado precondicionado. El paso es el producto residual·residual precondicionado dividido por la suma de cuadrados de las diferencias de la dirección sobre aristas válidas. Hay hasta cinco pasos en la aplicación. Eso no equivale a cinco ciclos de compensación óptica. No hay un bucle local de corrección geométrica y fotométrica de las imágenes.

**Correcciones verificadas:** cada componente conexa tiene un pistón libre. Se proyecta a media cero cada una, no solo el anillo completo. Se detiene la iteración si la norma residual cae a 10⁻¹³ de la inicial. Antes, una prueba de 50 pasos divergía tras converger por redondeo. La prueba discreta ahora recupera la solución conocida dentro de 10⁻¹⁰ ondas. La producción usa cinco pasos y no hereda esa garantía de precisión. El cambio no explica la discrepancia principal en anillos conectados.

## 5. Alternativa modal y convenciones

`src/core/optical_preprocessing.py` resta el cielo, alinea por correlación lineal con FFT y refinamiento parabólico subpíxel, desplaza la extrafocal mediante interpolación cúbica y obtiene el centro del promedio normalizado. Aplica un margen max(3 px, 0,15 R), renormaliza ambos flujos y devuelve la diferencia b−a y la media I.

`src/core/roddier.py` resuelve una forma débil lineal. Se evalúan los modos de disco completo antes de enmascararlos para no derivar el salto de la máscara. Para cada par de modos se acumula Gᵢⱼ = suma I ∇Zᵢ·∇Zⱼ en píxeles. El vector es −suma Zᵢ(b−a). Se resuelve el sistema sin el pistón, se escala por p²/(2 d λ 10⁻⁶) y se aplica la máscara. Sin d, la API devuelve una solución adimensional. La interfaz sí proporciona d. Una matriz singular no es una medición válida.

La base modal de `src/core/zernike.py` usa Noll, coordenada vertical creciente hacia abajo y normalización de disco. La base de `src/core/annular.py` usa y hacia arriba, coseno antes de seno y ortonormalización de los monomios radiales con momentos continuos del anillo de obstrucción ε. No intercambiar índices o signos sin transformación. Cambiar ε cambia la base aunque coincidan los números de modo.

Fourier ajusta 22 términos por mínimos cuadrados en sus muestras iluminadas y conserva como residuo W − suma cⱼ Zⱼ. Ese residuo no es Z23. La base discreta no es necesariamente ortogonal sobre una máscara irregular. El RMS de la interfaz se obtiene del mapa, no de la suma cuadrática de coeficientes. El motor modal conserva por defecto todos sus términos salvo el pistón.

## 6. Lectura, filtros y productos

`src/core/winroddier.py` interpreta la cabecera OPD como λ en nm y diámetro en mm. Divide las coordenadas físicas por D/2 y sitúa los puntos en su malla sin comprimir columnas vacías. Valida finitud, escala, unicidad y coincidencia de las dos mallas. En los paquetes completos infiere ε del término radial en la diferencia entre ambos OPD usando Z4 = √3 (2r²−1−ε²)/(1−ε²). Si el término es casi nulo utiliza el menor radio observado. Reaplica el filtro y rechaza conjuntos incoherentes. Un OPD suelto no aporta una descomposición: se muestra como un solo componente.

Predeterminados de referencia: desactivados Z1–4, Z7–8, Z16–17; residuo activo. La interfaz suma solo contribuciones marcadas. RMS = λ·std(W) con divisor N; PV = λ·(máximo − mínimo), ambos dentro de la máscara. Cambiar el pistón no debe cambiar estas métricas. El histograma muestra los coeficientes activos en nm. Restaurar modos recupera la selección del motor, no la del último usuario.

La PSF local es |FFT(M exp(2πiW))|² para amplitud uniforme en la máscara M. La vista usa relleno hasta cuatro veces el lado, limitado por tamaño, y escala angular D en píxeles de pupila dividido por el lado FFT, en λ/D por píxel focal. Se divide por (suma M)², el pico plano de la misma pupila. La vista usa 10 log₁₀ y rango de −50 a 0 dB. El porcentaje de pico es el máximo muestreado en el plano completo, no un Strehl observado. El modo ideal no altera el RMS. Sin parámetros opcionales, la función de biblioteca normaliza a su propio pico; no confundirla con la vista.

El interferograma suma dos haces coherentes. Para intensidad relativa J, coordenada u en píxeles y f ciclos por diámetro, la intensidad es (1+J+2√J cos(2π(W+f u/(2R))))/(1+√J)² en la pupila. f es el producto de franjas y factor de frecuencia. u es horizontal para franjas verticales y viceversa. No se ajusta el contraste al máximo de cada mapa. PSF e interferograma son simulaciones locales, también al abrir un OPD original.

La exportación conserva el mapa activo y máscara en NPZ, figuras, PSF activa e ideal, parámetros, coeficientes en ondas y selección en JSON. En Fourier se registra el modo de extracción, umbrales, radios por toma, d y límite de iteraciones. El último componente agregado figura en la selección, pero no es un coeficiente de Zernike. Los ficheros originales adjuntos se copian sin reescribirlos: no representan cambios manuales posteriores de casillas.

## 7. Fourier experimental anterior: resultados y lectura de la discrepancia

| Intra / extra | WR (nm) | Radial (nm) | Auto 16×16 (nm) | Error RMS auto | RMSE común auto (nm) | r auto |
|---|---:|---:|---:|---:|---:|---:|
| 0027 / 0012 | 338,74 | 385,29 | 341,25 | 0,74 % | 43,84 | 0,9918 |
| 0033 / 0017 | 353,45 | 397,22 | 375,06 | 6,11 % | 36,54 | 0,9951 |
| 0027 / 0017, cruce | 282,63 | 395,30 | 351,21 | 24,27 % | 221,30 | 0,764 |
| 0033 / 0012, cruce | 412,35 | 381,41 | 353,94 | 14,17 % | 152,27 | 0,941 |
| Ejemplo oficial | 12,45 | 20,92 | 22,30 | 79,12 % | 12,54 | 0,888 |

Los cruces cambian la pareja temporal sin aportar nuevas exposiciones. Los dos primeros casos se utilizaron para desarrollar el método, no constituyen una muestra ciega. El ejemplo usa parámetros de la cabecera intrafocal; la extrafocal está incompleta. Los dos FITS de AstroSurf contienen tarjetas no estándar. Para el análisis local, `docs/validate_pairs.py` comprueba cada huella antes de leer la matriz entera de 16 bits en su posición conocida. No es una reparación general del lector FITS.

El error relativo compara los RMS sobre sus máscaras propias. El RMSE compara las alturas en puntos comunes, interpolando en coordenadas unitarias de pupila. Por eso un 0,74 % de error en el RMS coexiste con 43,84 nm de diferencia espacial. En 0027/0012, Z5 pasa de 270,93 a 261,25 nm y Z6 de −39,52 a −67,79 nm. Un RMS parecido no implica el mismo astigmatismo. En 0033/0017, Z9 pasa de 264,22 a 265,34 nm. Z1 es arbitrario y no se usa como error.

La variante «Geometría OPD» vuelve a resolver usando centro, radios y soporte de la salida de referencia y remuestrea la entrada. Cambia también d y el dominio. Es un diagnóstico, no aísla solo la forma del borde. No usa amplitudes OPD como fuente de la inversión. La obstrucción sí procede del ajuste de las exportaciones. Los casos con islas se ven afectados por la corrección del pistón por componente. Para los dos pares iniciales da 344,04 y 341,69 nm. No equivale al modo Auto.

El diagnóstico FFT toma dos mapas finales en los mismos puntos, resta sus medias, rellena con cero el exterior y calcula una DFT ortonormal dividida por √N válido. Las bandas son [0,4), [4,12), [12,32) y ≥32 ciclos por diámetro. Su suma cuadrática recupera la desviación estándar por Parseval. La norma de la diferencia compleja conserva información de fase; restar dos normas no es lo mismo. La ventana de la máscara introduce mezcla espectral. No son espectros internos extraídos del ejecutable.

## 8. Reproducción y próximos experimentos

Desde el repositorio con su entorno Python y las referencias descomprimidas, definir ENTREGA como la carpeta con `datos/<caso>/{A,B}` y EJEMPLOS como la que contiene los FITS originales de AstroSurf. Ningún comando de esta lista ejecuta Wine.

```sh
python -m pytest -q -o addopts=
python -m docs.verify_exports "$ENTREGA/datos"
python -m docs.validate_pairs "$ENTREGA" "$EJEMPLOS"
python -m docs.audit_fourier "$ENTREGA" "$EJEMPLOS" ./auditoria-local
```

El tercer comando regenera el CSV radial. El cuarto escribe Informe.html y cinco CSV: Resumen, Extracción, Pupila, FFT y Zernike. Para ejecutar el original de nuevo seguir [las instrucciones de Wine](winroddier.md). La repetibilidad del OPD puede comprobarse sin dependencias mediante `verify_exports.py` incluido con los datos.

Las pruebas de `tests/core/test_fourier_audit.py` cubren la precisión de pantalla T150, bloques parciales, huecos, islas, un laplaciano conocido y Parseval. `test_winroddier.py` comprueba la base anular y la conservación del residuo; `test_curvature_physics.py` comprueba el modelo modal; `test_focal_plane.py` verifica difracción y franjas; `tests/gui/test_reference_ui.py` cubre apertura, selección y controles. No sustituyen la ejecución de WinRoddier ni una calibración independiente del instrumento.

**Siguiente ensayo decisivo:** usar tomas sintéticas con un solo modo conocido y variar por separado nivel de cielo, ganancia, desplazamiento subpíxel y desenfoque. Comparar primero centro y soporte, después la señal justo antes de invertir y por último la respuesta en cada modo. Medir por separado la máscara del primario, el borde del secundario y el interior. Reservar pares reales no usados en el ajuste. No escoger un multiplicador por pareja ni concluir exactitud física por igualdad de archivos.

Fuentes: [sitio y documentación del desarrollador](https://www.astrosurf.com/tests/roddier/projet.html), apartados Principe, Préférences, Extraction des plages, Test simple y Menus; ejecutable identificado arriba; exportaciones numéricas de estas cinco pruebas. Los resultados históricos del TFM se documentan aparte en [validacion.md](validacion.md).
