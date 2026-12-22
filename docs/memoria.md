# PyRoddier 2.0 · Memoria técnica del procesamiento óptico

**Autor: Adrián Hernández Padrón.** Origen académico: TFM de Astrofísica, Universidad de Granada, en colaboración con el Instituto de Astrofísica de Andalucía (IAA-CSIC). Código abierto bajo licencia MIT.

Versión 2.0.0 · De dos imágenes desenfocadas a una diferencia de camino óptico. Instrumento de trabajo: T150. Referencia de compatibilidad: WinRoddier 3.0. El capítulo de ejemplo usa la implementación Python, sin ejecutar el programa de referencia.

## 1. Objeto y guía de lectura

Una estrella desenfocada ilumina una superficie parecida a la pupila del telescopio. Una pendiente del frente desplaza rayos; una variación de pendiente cambia la densidad local de rayos. Comparar dos planos a ambos lados del foco proporciona información sobre la curvatura. El problema inverso consiste en estimar el frente que explica esa redistribución, con una obstrucción central y una frontera observada de forma imperfecta.

No se está fotografiando la superficie del espejo. La medida incluye el sistema óptico, la atmósfera y el detector. Una altura de camino óptico no es directamente una altura de material a retirar. Tampoco es posible recuperar un pistón absoluto a partir de intensidades.

**Recorrido de la memoria.** 2: adquisición, instalación y control. 3: FITS, ejes y registro. 4: señal, geometría y unidades. 5: inversión espectral. 6: compensación. 7: Zernike y métricas. 8: imagen focal e interferencia. 9: ejemplo completo. 10: datos exportados. 11: alternativas. 12: validación, incertidumbre y mantenimiento. Las secciones 13 y 14 documentan la edición de escritorio y sus exportaciones. La sección 15 resume el contraste directo con WinRoddier 3.0.

**Cadena de cálculo.** FITS intra y extra → niveles del sensor → orientación común → cuerdas y centrado → unión y señal → inversión y compensación → suma de frentes → selección anular → ajuste y residuo → filtro interactivo → OPD, PSF e interferograma. La rama de pantalla no modifica los valores del sensor.

**Notación.** D y F: apertura y focal. R: radio físico del primario. r: radio medido en píxeles. d: distancia de un plano al foco, no separación entre ambos. ε: radio interior dividido por el exterior. λ: longitud de onda de referencia. H: camino óptico en nm. W = H/λ en ondas. M: máscara de muestras válidas. A y B: intensidades intra y extra en ADU. Las coordenadas de las matrices son [fila, columna]; los centros se comunican como (x, y).

## 2. Adquisición y puesta en marcha

**Antes de medir.** Usar una estrella aislada, el mismo tren óptico y muestreo cuadrado, con desenfoques opuestos comparables. Conservar los FITS sin estirar. Vigilar saturación, fondo, nubes, deriva, arañas, estrellas vecinas, recorte del borde y variaciones de seeing. Registrar hora, filtro, exposición, ganancia, temperatura y sentido del movimiento de foco. Repetir varias veces alternando planos. Una pareja cruzada sirve para ensayar el programa, no necesariamente para describir la óptica en un instante.

La aplicación no aplica automáticamente un máster de bias, dark o flat, ni corrige píxeles calientes o saturación. Si se calibra, hacerlo de forma coherente en ambos planos y conservar los originales y el procedimiento. La calibración altera la señal; para cotejar programas proporcionar exactamente los mismos archivos a ambos.

**Escritorio 2.0.** Instalar el paquete del sistema desde la publicación v2.0.0 en GitHub. Abrir «Tomas», cargar las dos imágenes originales, seleccionar el perfil y pulsar «Reconstruir frente». El motor está incluido. Las secciones 13 y 14 describen esta ruta.

**Edición Qt desde código.** En la raíz del proyecto, con uv, ejecutar `uv sync --frozen --extra dev --python 3.12` y después `uv run --no-sync pyroddier`. Alternativamente instalar el wheel en un entorno virtual con `python -m pip install ruta_al_archivo.whl` y ejecutar `pyroddier`. El programa requiere un escritorio gráfico y las bibliotecas de plataforma de Qt. `pyroddier --smoke-test` abre brevemente la ventana, comprueba los iconos y termina. No equivale a analizar una pareja.

**Operación en Qt.** Abrir Configuración, elegir carpetas de imágenes y salida y guardar un perfil. Abrir la toma intra en su panel y la extra en el suyo. Centrar desplaza la vista, no los píxeles científicos. Ctrl + rueda cambia el zoom. Ctrl + Intro abre el test. Elegir expresamente «Fourier iterativo · Python», revisar apertura, focal, tamaño de píxel, binning y λ, y ejecutar. Para el caso de esta memoria usar 1500 mm, 12000 mm, 13,5 µm, 1×1 y 555 nm. La referencia de 555 nm es una convención de comparación, no una medición de la longitud efectiva del filtro R.

En Qt, el archivo `~/.pyroddier/config.json` guarda las rutas y el perfil seleccionado. Los perfiles viven en `~/.pyroddier/telescopes/`. El diámetro del secundario es información instrumental; no impone la máscara del método iterativo. El paso efectivo p es el tamaño físico multiplicado por el binning una sola vez. No introducir el paso ya combinado y volver a multiplicarlo.

## 3. Del sensor a dos matrices registradas

**Lectura.** `src/common/utils.py` abre con Astropy la unidad primaria del FITS. Exige una imagen 2D; no selecciona planos de un cubo. Astropy interpreta el escalado FITS, incluido BZERO. El visor conserva el tipo nativo devuelto; el procesado interpola en doble precisión. El motor rechaza intensidades no finitas. El escalado a gris de la previsualización no alimenta la inversión.

**Orientación.** Definir el origen de la matriz en la esquina superior izquierda, con x creciente hacia la derecha. El visor muestra la extra girada 180°. Al pasar al motor iterativo se deshace esa transformación para que la entrada de su API sean dos sensores originales. La orientación final de B equivale a B[f,c] = extra[alto−1−f, ancho−1−c]. No girar antes de invocar `reconstruct_iterative`. El giro relativo no supone una calibración de norte y este en el cielo.

**Dos nociones de centro.** La vista usa centro de masa con descarte de intensidades bajas y muestra un recorte de 250 × 250; si falta imagen puede haber relleno. No es el centro científico del motor iterativo. Este vuelve a las matrices completas. El orden importa si las dimensiones no son divisibles por 16.

**Nivel automático.** Para cada sensor de L filas y C columnas, a = suelo(L/16), b = suelo(C/16). Formar una tabla de 16 × 16 medias de bloques a × b que comienzan en el origen. Descartar bandas incompletas finales solo en esta reducción. El nivel T es la semisuma de la menor y la mayor de esas 256 medias. Exigir contraste. No sustituir T por un porcentaje de pantalla redondeado.

**Cuerdas.** Umbralizar con I ≥ T. En cada fila ocupada localizar el primer y último píxel, l y u. La anchura es w = u−l+1. El área geométrica S es la suma de w; el centro es la media de ((l+u)/2, fila) ponderada por w. Así r = √(S/π). Los agujeros cuentan en S, pero no se rellenan las intensidades. Una estrella secundaria puede sesgar toda una cuerda. Rechazar pupilas vacías o que toquen el borde.

**Registro.** Trasladar ambos centros al píxel (s/2−1, s/2−1) de una ventana local par. Leer cada posición en la imagen original desplazada mediante los cuatro pesos bilineales (1−u)(1−v), u(1−v), (1−u)v, uv para las partes fraccionarias u, v. Fuera del sensor se usa cero. Redondear el resultado inicial al entero más próximo. No redimensionar ambas pupilas para obligarlas a tener idéntico radio.

## 4. Geometría, señal y escala física

El cono paraxial de semiángulo α cumple tan α = D/(2F). A distancia d del foco tiene radio d tan α. Si ese radio mide r píxeles de paso p en mm, d = 2rpF/D. El recorrido compatible emplea d = redondear a 0,001 mm de (redondear(rᵢ) + redondear(rₑ)) p F/D. Este redondeo no se aplica al radio de la inversión. El programa exige 0 < d < F.

**Soporte dinámico.** Cada ciclo determina U = (A ≥ Tᵢ) o (B ≥ Tₑ). Recalcular centro y r por cuerdas sobre U. Definir ρ² = ((x−cx)² + (y−cy)²)/r². Contar como huecos los píxeles que no están en U y tienen ρ² < 0,9. Con K huecos, ε = √(K/π)/r. El límite 0,9 se aplica a la distancia al cuadrado. Es un estimador de área oscura, sensible a sombras, ruido y defectos; no una medición mecánica del secundario.

En U y donde A+B no sea cero, la fuente adimensional es g = (A−B)/(A+B). En otro caso se escribe cero. Multiplicar los dos planos por la misma constante positiva conserva el cociente, pero un fondo aditivo común aumenta el denominador y una ganancia relativa introduce señal. No hay división por el flujo integrado ni corrección gaussiana en esta rama. Invertir A y B cambia el signo del cociente y la interpretación de la compensación.

**Dimensiones.** A partir de aquí convertir F, d y R = D/2 a nm. Definir cᵢ = −F(F−d)/(dR²) y cₑ = F(F+d)/(dR²). Ambos tienen unidades de nm⁻¹. La curvatura recuperada se escala con el primero; al corregir intensidades se usa un factor por plano. El signo negativo forma parte de la convención intra/extra.

## 5. Reconstrucción espectral de cada incremento

La ecuación de transporte de intensidad relaciona la variación longitudinal de I con la divergencia del flujo transversal: ∂I/∂z = −∇·(I∇H) si H se expresa como camino óptico en unidades de longitud coherentes. Para iluminación constante en el interior queda un laplaciano. Los bordes y la variación de iluminación impiden identificar toda la solución con una división espectral única. El procedimiento discreto siguiente reproduce una convención de software; no se deduce íntegramente de esa aproximación física.

**Malla.** N es la menor potencia de dos que cubre las cuatro dimensiones de entrada, mínimo 128 y máximo admitido 4096. La ventana local tiene lado s = mínimo(N, 2 techo(1,3 máx(rᵢ,rₑ)+10)), limitado a 1024. Centrar g en una matriz N × N inicialmente nula. El relleno mantiene el muestreo espectral del sensor aunque gran parte de él esté oscura.

**Transformada.** La DFT directa suma f[x,y] exp(−2πi(kx x + ky y)/N). La inversa usa signo positivo y divide por N². Los índices son enteros con frecuencias negativas en la mitad alta. Para cada frecuencia no nula dividir el espectro por r²(kx²+ky²). Hacer cero la componente constante. Sea V la parte real de la inversa. La frecuencia cero no proporciona una referencia de pistón.

**Realimentación.** Calcular en ambos ejes la segunda diferencia obtenida aplicando dos derivadas centradas: (V[j+2]−2V[j]+V[j−2])/4 en el interior. En el segundo y penúltimo índice se usa el vecino interior a dos pasos menos el valor propio, dividido por cuatro; el extremo no contribuye en ese eje. Sumar ambos ejes y multiplicar por r². Medir la norma euclídea de la diferencia respecto de g en U. Reponer allí g y conservar la curvatura estimada fuera. Repetir hasta observar tres errores consecutivos e1 > e2 < e3; se conserva el paso que detecta el mínimo, no se retrocede al segundo. Límite de protección: 20 pasos por ciclo.

**Escala y precisión.** El incremento físico es ΔH = V (N/2π)² / cᵢ. En `src/core/legacy_fft.py` se reordenan los índices por inversión de bits y se combinan bloques radix 2. Ángulos, raíces y operandos intermedios se redondean en precisión simple; las últimas sumas de cada fila se guardan en doble. Las transposiciones cambian el eje. Una biblioteca FFT convencional puede ser físicamente razonable y, sin embargo, alterar el mínimo observado y la siguiente compensación. No se aplica un factor ajustado a cada pareja.

## 6. Reproyección de rayos y corrección de intensidad

Se suman tres incrementos de frente, pero solo se corrigen las imágenes entre los ciclos 1 y 2 y entre 2 y 3. Se deriva el incremento del ciclo actual, no el acumulado. Las coordenadas adimensionales se miden en radios de pupila.

**Gradiente.** Para un píxel válido y un eje, sumar las diferencias orientadas con los vecinos válidos y dividir por su número. Con dos vecinos es una diferencia central, con uno es unilateral y sin vecinos es cero. Multiplicar por r. Repetir para obtener Hxx, Hyy y Hxy, esta última derivando la componente vertical respecto de x. No derivar el salto artificial de una máscara rellena de ceros.

**Desplazamiento.** Sea G el gradiente de ΔH, J su hessiano y t el radio por cuerdas de la imagen que se está corrigiendo. Para cada plano, leer en (x,y) + c t G usando su propio c y bilineal sin redondear las intensidades corregidas. El signo del eje vertical es coherente con la indexación en filas. Los dos planos tienen desplazamientos opuestos y módulos ligeramente distintos.

**Fotometría.** El cambio de área local de la transformación se representa por det(Id+cJ) = 1 + c(Hxx+Hyy) + c²(Hxx Hyy−Hxy²). Multiplicar el valor interpolado por ese determinante. No tomar su valor absoluto ni normalizar al pico. Si el mapeo se pliega, el modelo geométrico de un solo rayo por posición deja de ser fiable. Una coincidencia numérica entre programas no resuelve ese problema físico.

**Salida.** Mantener Tᵢ y Tₑ, pero volver a medir U, r y ε después de cada compensación. Al terminar el tercer ciclo, H es la suma de los tres ΔH. Conservar M = U y ε² ≤ ρ² ≤ 1. La superficie de las cuerdas, la máscara binaria U y los puntos entregados por M son tres conjuntos diferentes. El ajuste utiliza solamente M.

## 7. Base anular, filtrado y estadísticos

Normalizar x′ = (x−cx)/r e y′ = (cy−y)/r. El eje y′ es óptico, positivo hacia arriba. Sea z = x′+iy′. Para frecuencia azimutal m no negativa se ortonormalizan las potencias radiales sobre el anillo continuo con peso de área. La matriz de Gram para índices j,k desde cero es Gjk = (1−ε^(2a))/(a(1−ε²)), con a = m+j+k+1. Si G = LLᵀ, las filas de la inversa de L proporcionan los coeficientes de los polinomios en ρ². Multiplicar por z^m y, para m distinto de cero, por √2. Tomar parte real para coseno e imaginaria para seno. Esto fija signo, orientación y normalización sin ajustar a coeficientes de referencia.

| Índice | Familia | Orden angular |
|---|---|---|
| 1; 2–3; 4 | Pistón; inclinaciones; desenfoque | 0; 1; 0 |
| 5–6; 7–8; 9–10 | Astigmatismo; coma; trébol | 2; 1; 3 |
| 11; 12–13; 14–15 | Esférica; astigmatismo secundario; tetrafoil | 0; 2; 4 |
| 16–17; 18–19; 20–21 | Coma y trébol secundarios; pentafoil | 1; 3; 5 |
| 22 | Esférica secundaria | 0 |

**Ajuste.** Cada fila de la matriz B contiene los 22 valores de la base en un punto de M. Resolver por mínimos cuadrados el mínimo de la norma de H−Ba. Exigir rango 22. Guardar a en ondas dividiendo por λ y guardar (H−Ba)/λ como mapa residual. El multiplicador interno 1 del residuo no es Z23. La máscara discreta irregular no garantiza ortogonalidad exacta: el producto entre columnas puede no anularse.

**Selección.** La configuración de comparación quita Z1–4, Z7–8 y Z16–17 e incluye el residuo. Desactivar un término no reajusta los demás. Para reconstruir la selección sumar cada aⱼ Zⱼ activo más el residuo si está marcado. Colores similares no demuestran alturas iguales. RMS = √(suma de (W−media)² / número de puntos válidos); PV = máximo menos mínimo. Multiplicar por λ para nm. La cuadratura de los coeficientes no sustituye al RMS espacial.

## 8. PSF e interferograma: modelos y controles

**PSF WinRoddier (+Z4).** Con 22 términos ajustados y residuo, la vista inicial en los casos estudiados forma Wf = W + a4 Z4. El término a4 está en ondas. Se añade incluso si Z4 ya figura en W. No se altera W en el mapa, el RMS ni el interferograma. La matriz compleja de 1024 × 1024 usa precisión mixta. El recorte de intensidad |FFT|²/1024⁴ mide 2 redondeo(r) por lado; el cero está en el índice redondeo(r)−1 de cada eje desde cero. Para la PSF ideal se anula toda la fase. El cociente numérico usa el pico ideal. La vista compatible aplica a cada recorte el contraste lineal t = (I − mínimo)/(máximo − mínimo) y las rampas RGB = redondear(510t − (0; 127,5; 255)), limitadas a [0,255]. La escala de colores no mide pérdida de pico. Comparando los PNG generados desde FITS con capturas nativas de la PSF original, los 81 616 píxeles de las dos parejas temporales coinciden. En los cruces difieren 9 y 40 píxeles por un nivel de color. En cinco casos, al partir del OPD original y su ajuste, el máximo error puntual relativo al pico de la PSF fue inferior a 2 × 10⁻¹⁶. Partiendo de los FITS fue inferior a 1,64 × 10⁻⁵. Véanse optica.md y resultados/Optica.csv.

**PSF del frente activo, sin Z4 adicional.** Se simula difracción escalar de Fraunhofer monocromática con amplitud uniforme en M. El campo complejo es P = M exp(2πiW). En el visor se usa I = |FFT(P)|²/(suma M)², con frecuencia cero centrada. No se vuelve a dividir W por λ. La referencia es la misma máscara con fase nula, no un disco sin obstrucción. La API de bajo nivel también permite normalizar por el pico propio; esa opción no sirve para comparar pérdidas de pico.

Rellenar con ceros hasta cuatro veces el lado, moderando el factor para matrices grandes y eligiendo un tamaño eficiente. El relleno interpola el muestreo, no añade resolución física. Con diámetro de pupila dpx y Nf muestras por eje, el incremento angular en ese eje es dpx/Nf unidades λ/D. En radianes multiplicar por λ/D en unidades homogéneas. Se presenta 10 log10 de la intensidad con suelo numérico 10⁻¹⁰ y escala visual −50 a 0 dB. El pico relativo procede de la intensidad lineal sin recorte. Depende de la malla, la selección y la máscara. No es un Strehl experimental ni incluye seeing, espectro, píxeles del detector o exposición.

**Interferograma.** El haz de prueba tiene intensidad unidad. El de referencia tiene intensidad J y amplitud √J. La portadora f es franjas por diámetro multiplicadas por el factor de frecuencia. Con u = x−cx para franjas verticales o cy−y para horizontales, la intensidad en M es [1+J+2√J cos(2π(W−f u/dpx))]/(1+√J)². Por defecto f = 8, J = 1 y franjas verticales. Fuera de M se escribe cero en PyRoddier y uno en WinRoddier: comparar solo en M. El mayor error absoluto desde FITS en M fue 4,05 × 10⁻⁵ (redondeado por exceso). El divisor es el máximo constructivo teórico, no el máximo observado. Con J=0 desaparece el contraste. Con J=1, f=0 y W=0,5 ondas hay cancelación total. Una portadora demasiado alta produce aliasing. La inclinación del frente también modifica las franjas; no esperar contar f en un frente aberrado.

**Controles independientes.** Para una pupila plana y circular de obstrucción ε, la amplitud radial teórica es 2[J₁(t)−εJ₁(εt)]/[t(1−ε²)], t = π ángulo en λ/D. Comparar la intensidad con su cuadrado. Comprobar conservación de energía al cambiar la fase, desplazamiento por inclinación e invariancia de intensidad focal al pistón. Para las franjas sumar directamente los campos complejos y contrastar el módulo cuadrado. Estas pruebas verifican los modelos simulados, no la calidad real del espejo.

## 9. Ejemplo trazable: T150, 0027/0012

Abrir `images/Intrafocal-0027R.fit` y `images/Extrafocal-0012R.fit`, sin girar archivos. Son matrices 2048 × 2048. Cada bloque de reducción contiene 128 × 128 muestras. Se obtienen Tᵢ = 901,52670288 y Tₑ = 901,27197266 ADU. Los radios iniciales son 101,723241 y 98,718668 px. Por tanto d = (102+99) × 0,0135 × 12000/1500 = 21,708 mm. N = 2048.

| Ciclo | Radio px | ε | Píxeles de unión | Pasos FFT |
|---|---|---|---|---|
| 1 | 103,533016 | 0,398922 | 28 243 | 3 |
| 2 | 102,736739 | 0,418877 | 27 054 | 3 |
| 3 | 102,261599 | 0,426213 | 26 466 | 4 |

El anillo final contiene 25 683 puntos. El centro local es (143,162451; 141,378261) px. Z5 = 270,925011709 nm y Z6 = −39,518705107 nm. Con el filtro inicial, RMS = 338,738708911 nm y PV ≈ 2140,90 nm. El máximo de la PSF compatible vale el 5,162 % y el de la PSF del frente sin Z4 adicional el 4,389 % del pico ideal para esta malla. Cambiar el tamaño de la ventana o el relleno puede cambiar el pico muestreado incluso manteniendo el mapa.

![Resultados del caso T150](resultados/ejemplo.png)

Figura 1. Ejecución local de PyRoddier Desktop 2.0: OPD filtrado, portadora vertical de ocho franjas con J = 1, PSF WinRoddier y términos seleccionados. Ejemplo de desarrollo, no observación de validación ciega.

## 10. Contrato de salida y reproducción

**Edición Qt.** Exportar a una carpeta nueva. `wavefront.npz` conserva waves (matriz de la selección en ondas), mask (soporte), wavelength_nm, interferogram (intensidad relativa), psf_db y psf_extent_lambda_D (límites de los píxeles extremos: izquierda, derecha, abajo, arriba). La PSF guardada en la matriz es la activa aunque se muestre la ideal. No medir alturas a partir de los colores PNG. La PSF puede tener dimensiones distintas del mapa de pupila.

`zernike.csv` contiene modo, nombre, estado activo 0/1 y amplitud con signo en ondas y nm, salvo en un OPD sin tabla modal. `zernike_coeffs.json` guarda el motor, versión, convención, parámetros, componentes, selección, métricas y, cuando procede, geometría de los ciclos. La lista de componentes puede incluir el residuo; la de coeficientes no. Los PNG muestran frente, interferograma, histograma y las dos PSF con la ampliación vigente. Una exportación no sustituye a los FITS para recalcular otra base.

**Comprobación externa.** Desde la carpeta exportada, con NumPy instalado:

```python
import numpy as np
with np.load('wavefront.npz', allow_pickle=False) as d:
    h = d['waves'][d['mask'].astype(bool)] * d['wavelength_nm']
    print(h.size, h.std(), np.ptp(h))
```

Para reproducir el frente sin interfaz, en la raíz del proyecto:

```python
from src.common.utils import load_fits_image
from src.core.iterative import reconstruct_iterative
from docs.compare_opd import filtered
a = load_fits_image('images/Intrafocal-0027R.fit', native=True)
b = load_fits_image('images/Extrafocal-0012R.fit', native=True)
q = reconstruct_iterative(a, b, 1500, 12000, 13.5, 555)
print(q['extraction'])
print(q['zernike_coeffs'][:22] * 555)
print(filtered(q)[q['annular_mask']].std())
```

`q['wavefront']` es el frente acumulado antes del filtro en esta API; no confundirlo con `waves` del NPZ. Archivar FITS, hashes, parámetros, versión y condiciones de captura junto a la exportación.

## 11. Otros motores y archivos de referencia

**Modal · Noll.** Los recortes se corrigen restando la mediana del borde y truncando negativos. El registro usa correlación e interpolación subpíxel. El promedio de ambas imágenes normalizadas suministra el centro y un perfil radial por píxeles; su cruce con una fracción del máximo establece el anillo. Se amplía el soporte en el mayor de 3 px y 0,15r, se normaliza otra vez cada flujo y se calcula extra menos intra. La iluminación media pondera el producto de gradientes de modos de disco extendidos antes de aplicar la máscara. Se resuelve G a = b sin pistón, con Gij = suma de I ∇Zi·∇Zj y bi = −suma de Zi por la diferencia. Escalar por p²/(2dλ) en unidades homogéneas. No identificar los índices de Noll con los de la base anular.

**Fourier experimental.** Conserva los modos radial, contorno manual en ADU y automático 16 × 16. Utiliza normalización de flujo, denominador regularizado, proyección exterior y un laplaciano de vecinos iluminados con precondicionador FFT. No reproduce los tres ciclos. Las discrepancias de la sección histórica del anexo pertenecen a esta ruta. No seleccionar «auto» como sustituto de «Fourier iterativo».

**Wine y OPD.** En Linux sin empaquetar, el controlador opcional ejecuta una copia local verificada de WinRoddier. No se incluye el ejecutable. El OPD contiene λ y diámetro en cabecera, luego x, y físicas y fase en ondas. La apertura conjunta de front.opd, full.opd y coefficients.txt permite recuperar el filtro y verificar su coherencia. El completo excluye el pistón. Un OPD aislado permite visualizar el mapa, no reconstruir los coeficientes originales de forma inequívoca. Nunca se cambia de motor automáticamente si falla el externo.

## 12. Validación, diagnóstico y mantenimiento

**Evidencia.** Distinguir tres preguntas: repetición de la misma ejecución, concordancia entre programas y validez física. Las exportaciones repetidas prueban la primera. El cotejo de las coordenadas, el OPD, las frecuencias y los 22 modos prueba la segunda solo en los casos observados. Una calibración con una fuente y aberraciones conocidas, distintas adquisiciones y un instrumento independiente es necesaria para la tercera.

**Procedimiento.** El anexo presenta los cinco casos. `docs/resultados/Zernike.csv` conserva los 110 pares. Δ = Py−WR; error porcentual = 100 |Δ|/|WR|, sin valor si WR es cero. Cerca de cero el porcentaje es inestable. Examinar por separado pistón, modos filtrados, modos activos y residuo. El RMSE espacial usa la raíz de la media del cuadrado de la diferencia punto a punto, sin recentrar. El espectro por bandas se calcula sobre mapas finales centrados y la misma ventana. No es la FFT interna del inversor.

**Si algo falla.** Sin contraste: comprobar HDU, saturación y fondo. Pupila recortada: inspeccionar los cuatro bordes y estrellas ajenas. Inclinación dominante: revisar registro y selección Z2/Z3 antes de interpretar el pico. Signo opuesto: comprobar intercambio de planos, giro doble, origen y convención angular. RMS parecido pero mapas distintos: verificar máscara, residuo, ejes y modos individualmente. No compensar con un multiplicador por pareja.

**Arquitectura.** `src/main.py` abre la aplicación. `src/gui/main_window.py` mantiene rutas y matrices. `src/gui/dialogs/roddiertest.py` valida controles. `src/gui/workers.py` separa la tarea numérica del hilo de interfaz. La cancelación es cooperativa, no instantánea. `src/core/extraction.py`, `iterative.py`, `legacy_fft.py` y `annular.py` contienen la ruta principal. `psf.py` e `interferometry.py` generan los productos derivados. `roddiertestresults.py` combina modos, representa y exporta. Los scripts de docs no intervienen en el cálculo interactivo.

**Control de cambios.** Ante otra interfaz, FFT, biblioteca o arquitectura, repetir las pruebas sintéticas y los casos reales. Guardar tiempo de arranque, tiempo de cálculo, pico de memoria, número de pasos, máscara, error por modo y RMSE del mapa. No confundir una prueba de arranque sin pantalla con una revisión interactiva en Windows, macOS y Linux. El acelerador opcional en C++20 (native/inverse.cpp) divide las filas entre trabajadores, transpone por bloques y sincroniza los ejes. Su salida física y el criterio de parada se comparan con la implementación NumPy; esta última se utiliza cuando no está instalado. La muestra de interfaz de esta memoria corresponde a la edición Qt, que se conserva como referencia durante el desarrollo de la edición Tauri.

## 13. PyRoddier Desktop · Tauri, React y motor local

**Autor del software: Adrián Hernández Padrón.** El pie abre la ficha de autoría y cita. No atribuye al autor del programa los datos del observador. La ficha identifica el origen académico, sin implicar aval de una versión concreta por parte de las instituciones.

La nueva edición separa el escritorio (Tauri 2 y Rust), la interfaz (React y TypeScript) y la sesión científica local (Python, NumPy y aceleración opcional C++20). Rust muestra los diálogos de selección, abre el proceso de cálculo y le envía solicitudes JSON por entrada estándar. No hay un servidor HTTP de cálculo. El motor conserva matrices de precisión completa y devuelve vistas PNG y métricas, no ejecuta expresiones recibidas de la interfaz.

**Tomas.** Seleccionar ambos FITS. La previsualización se centra mediante cuerdas y usa percentiles 0,5 y 99,9 del recorte para contraste, no para el cálculo. Si no puede extraer cuerdas se intenta un centro de masa exclusivamente para la vista. Los perfiles Tauri se guardan en almacenamiento local del visor, no en la carpeta de perfiles Qt.

**Frente de onda.** La ruta de cálculo es Fourier iterativo. Se puede abrir también un OPD. La PSF compatible se muestra con el recorte original. La PSF sin Z4 adicional se muestra en un recorte central de aproximadamente ±16 λ/D por eje y la matriz se exporta sin ese recorte. Franjas indica la frecuencia efectiva por diámetro. El tiempo mostrado corresponde a reconstrucción o lectura de OPD, no a arranque, carga previa de FITS ni visualización.

![Resultado de escritorio con 0033/0017](resultados/Resultados.png)

## 14. Exportación, referencia y límites de la edición Desktop

En modo compatible el NPZ añade psf_wr y psf_ideal_wr en intensidad lineal sin normalizar al pico. El JSON indica la dimensión de FFT, el diámetro en píxeles, la convención y el Z4 adicional en nm. No confundir la intensidad de la PSF ideal con la de un disco sin obstrucción.

**Zernike.** Marcar un modo solicita una nueva suma de componentes y nuevos productos, sin repetir la inversión. El TXT de comparación debe proceder de la misma adquisición y opciones. Los filtros cambian el frente representado, no los coeficientes del ajuste original. En la tabla se distingue Δ en nm del error absoluto porcentual. La referencia nula no tiene porcentaje definido.

**Exportación.** En esta edición la carpeta se crea con fecha, hora y microsegundos. Contiene resultados.json (autor del software, versión, perfil, motor, geometría, filtro y coeficientes en nm), wavefront.npz (waves, mask, wavelength_nm, interferogram y psf_db), front.png, interferogram.png, psf.png e ideal.png. Con descomposición se incluye zernike.csv; si se cargó un TXT se añaden los valores de WinRoddier, Δ, error absoluto y porcentaje. La convención de los ejes es la de la sección 8. Para recuperar la escala angular del NPZ usar diameter_px dividido por psf_fft de resultados.json, no por el ancho del recorte de WinRoddier.

**Comprobaciones.** En la prueba local con 0027/0012, las cinco matrices y escala comunes al NPZ Qt y al de Tauri (waves, mask, wavelength_nm, interferogram, psf_db) coincidieron elemento a elemento. Con 0033/0017, el ejecutable Linux con motor empaquetado mostró 353,45 nm de RMS, 2201,47 nm de PV y 23 301 puntos. Estas mediciones no certifican otros sistemas.

![Ficha de autor y cita](resultados/Autor.png)

**Alcance.** Qt sigue disponible para las otras ramas, la automatización con Wine y sus opciones de exportación. La nueva interfaz no es una conversión integral de todas las herramientas históricas. Mantener el número de versión y los ajustes al citar resultados. Consultar desktop/README.md para compilación y dependencias.

## 15. Validación directa de la versión 2.0

**Referencia y candidato.** Se ejecutó WinRoddier 3.0 bajo Wine y se comparó con el motor extraído del instalador Linux de PyRoddier 2.0.0. El candidato recibió exclusivamente las dos tomas y la configuración del instrumento. Se usaron extracción automática, fuente en el infinito, 555 nm y modos iniciales. Se exigieron las mismas coordenadas de la pupila con tolerancia de 10⁻¹⁰ radios, sin interpolar ni ajustar una escala.

**Muestra.** Nueve parejas sintéticas nuevas cubren sensores de 128 × 128 a 512 × 512, uno rectangular, radios nominales de 29 a 145 px, obstrucción de 0 a 48 %, variaciones de iluminación, posición y ruido. Los cinco casos anteriores incluyen las dos parejas del T150, dos cruces de sus tomas y el ejemplo oficial. En este último se reescribieron las matrices sin cambiar sus valores porque las cabeceras originales no eran válidas.

| Diferencia máxima | Nueve ensayos nuevos | Cinco casos previos |
|---|---|---|
| RMS del frente (nm) | 0,00001125 | 0,00061111 |
| Pico a valle (nm) | 0,00010271 | 0,00553028 |
| OPD puntual (nm) | 0,00030856 | 0,00819167 |
| Coeficiente Z2–Z22 (nm) | 0,00006927 | 0,00417171 |
| PSF / pico original | 6,435 × 10⁻⁷ | 1,631 × 10⁻⁵ |
| Interferograma (0–1) | 1,203 × 10⁻⁶ | 4,048 × 10⁻⁵ |

**Lectura.** Se contrastaron 307 414 puntos del frente y 308 coeficientes, con Z1 separado. En las imágenes de PSF a escala nativa difieren 50 de 475 756 píxeles, como máximo un nivel por canal de 255. La comparación visual es complementaria a la de intensidades lineales.

**Límites.** Los cruces no son observaciones independientes. Los ensayos sintéticos prueban el procesamiento de imágenes, no la recuperación de una fase física conocida. Las cifras no se extrapolan a cualquier sensor o ajuste. El protocolo, los datos completos y los errores por modo se encuentran en docs/paridad-2.md y docs/resultados/v2 de la versión publicada.

**Fuentes.** F. y C. Roddier, «Wave-front reconstruction from defocused images and the testing of ground-based optical telescopes», JOSA A 10, 2277–2287 (1993). V. N. Mahajan, «Zernike annular polynomials for imaging systems with annular pupils», JOSA 71, 75–85 (1981). R. J. Noll, «Zernike polynomials and atmospheric turbulence», JOSA 66, 207–211 (1976). Documentación del proyecto WinRoddier en AstroSurf. Para decisiones de implementación, huellas, versiones y límites consultar el [anexo de auditoría](motor.md).
