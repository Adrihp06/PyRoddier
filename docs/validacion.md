# Validación del motor modal de PyRoddier

> Este informe corresponde al motor modal y a la comparación inicial de capturas.
> Para la validación numérica posterior con los mismos FITS, véase
> [WinRoddier 3.0 y Fourier](winroddier.md).

**Resultado:** se recuperan amplitudes y signos conocidos en simulación. Hay similitud de forma con algunas capturas de WinRoddier, no equivalencia numérica demostrada. No usar estos resultados por sí solos para ajustar un espejo.

![Comparación con las figuras 13–16 del TFM](comparacion_tfm.png)

## Qué se calcula

Se presupone iluminación comparable, dos planos a igual distancia `d` a ambos lados del foco, desplazamientos pequeños y un único frente común. Se gira la extrafocal 180° una sola vez, en la carga de la GUI. Sobre los recortes se estima el fondo por la mediana del borde, se alinea por correlación con interpolación del pico y se estima el anillo con el perfil radial. Se conserva un margen alrededor de ambos bordes para no eliminar su señal. No equivale a una calibración con dark y flat. La resta de imágenes normalizadas **por flujo** integra cero.

Para un rayo que atraviesa la pupila en posición `u` con pendiente adicional `∇W`, el detector registra `u(1−z/f) + z∇W`. Tras invertir la extrafocal, el desplazamiento extra menos intra es `−2f∇W`. Al expresar el camino óptico en coordenadas proyectadas `u·d/f` y usar píxeles de paso `p`, la conservación de flujo a primer orden da:

`∑ Zᵢ (extra − intra) = −(2d λ / p²) ∑ⱼ aⱼ ∑ I_media ∇Zᵢ · ∇Zⱼ`.

Las longitudes se convierten a mm. Los gradientes son por píxel. Se resuelve conjuntamente en modos de Noll (coeficientes en ondas, fase positiva `2πW/λ`), sin dividir por intensidades oscuras ni derivar una máscara binaria. El pistón no es observable. El registro absorbe desplazamientos: los términos Z2 y Z3 son residuales, no una medida absoluta del apuntado. El RMS mostrado es la desviación espacial de la suma activa dentro del anillo; los modos de disco no son ortogonales allí. Z5+ significa omitir Z1–Z4, no ajustar un plano sobre el anillo.

## Pruebas independientes

`tests/core/test_curvature_physics.py` genera imágenes sin utilizar el inversor ni su base de Zernike. Para 0,25 λ de astigmatismo Z6 a 555 nm:

| Modelo directo | Resultado Z6 |
| --- | ---: |
| Rayos, disco, radio 50 px | 0,2497 λ |
| Rayos, obstrucción 50 %, radio 50 px | 0,2487 λ |
| Rayos, obstrucción 50 %, radio 100 px | 0,2485 λ |
| Difracción de Fresnel, obstrucción 50 %, suavizado σ=1,5 px | 0,2421 λ |

En Fresnel se estimaron 19,50 mm frente a los 20 mm introducidos. El borde difractado afecta a la estimación del radio. Estos ejemplos no validan por sí solos todos los modos ni el régimen no lineal. Se comprueban también mezclas de Z4–Z6, ganancias y fondos distintos, el sentido de registro, el cambio de longitud de onda, el relleno con ceros y un centro no simétrico.

## FITS del repositorio

Emparejados por proximidad temporal. T150-OSN, apertura nominal 1500 mm, focal 12000 mm, píxel 13,5 µm, binning 1×1, recorte 250×250, 23 términos. El filtro es R: **555 nm es una referencia de expresión**, no una medición de la longitud de onda efectiva. El desenfoque se estima del radio, no de una lectura independiente del enfocador.

| Intra / extra | Umbral | d (mm) | RMS (λ) | Pico-valle (λ) | RMS Z5+ (λ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0027 / 0012 | 0,5 | 20,486 | 1,8700 | 8,6361 | 0,8756 |
| 0033 / 0017 | 0,5 | 20,116 | 2,3615 | 9,7677 | 0,9118 |
| 0027 / 0012 | 0,3 | 21,315 | 1,9289 | 9,4951 | 0,9089 |
| 0033 / 0017 | 0,3 | 20,923 | 2,4503 | 10,5542 | 0,9560 |

## Contraste con el TFM, §5.1

La memoria describe tres pares de dos telescopios; solo hay dos pares del T150 en `images/`. Las figuras no dan los nombres de los ficheros ni una tabla de coeficientes o una escala física común. Las figuras 17–18 representan únicamente la inclinación. No se asigna a priori ninguna pareja a una figura.

Para las figuras 13–16 el script extrae la captura de WinRoddier del PDF. Compara el orden de los tonos (de magenta a rojo) con la altura calculada mediante correlación de Spearman, entre 0,62 y 0,94 radios, sin adaptar orientación, signo ni modos. Omite grises y transiciones ambiguas. La segunda cifra resta por separado un plano a los tonos y al mapa antes de ordenar. **Es una aproximación visual**, sensible a la paleta, a la compresión y a la geometría elegida. No es un porcentaje de exactitud ni una comparación de valores en ondas.

| Figura (umbral) | 0027 / 0012: ρ / sin plano | 0033 / 0017: ρ / sin plano |
| --- | ---: | ---: |
| 13 (0,5) | −0,572 / −0,295 | −0,583 / 0,034 |
| 14 (0,3) | −0,080 / −0,325 | −0,047 / 0,074 |
| 15 (0,5) | 0,875 / 0,400 | 0,842 / 0,709 |
| 16 (0,5) | 0,768 / −0,284 | 0,728 / 0,064 |

La figura 15 es la referencia más parecida. En la 16 la similitud se explica sobre todo por la inclinación. No se reproducen las figuras 13–14. Para confirmar paridad se necesitaría una salida numérica de WinRoddier vinculada a los FITS concretos, con el mismo desenfoque, orientación, máscara y selección de modos.

## Reproducción

Desde la raíz, en un entorno con las dependencias de desarrollo:

```sh
QT_QPA_PLATFORM=offscreen python -m pytest
# Solo para extraer las capturas del PDF, instalar pypdf en el entorno de análisis.
python -m docs.compare_tfm
```

La segunda orden regenera `docs/comparacion_tfm.png` y muestra las métricas. No hace falta tener instalado WinRoddier.
