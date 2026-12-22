# PyRoddier 2.1 · Propuestas para la próxima versión

Estado: propuestas registradas, todavía sin implementar. Mantener el motor compatible con WinRoddier 3.0 como referencia y repetir la [validación de la 2.0](paridad-2.md) antes de publicar. Las nuevas métricas no deben alterar el OPD ni la selección inicial de modos.

## Objetivo científico: incertidumbre entre observaciones

Estimar la repetibilidad de RMS, PV y cada coeficiente de Zernike con varias parejas independientes del mismo instrumento. Mostrar número de parejas, dispersión y método de estimación. No tratar los cruces de las mismas exposiciones como mediciones independientes. Si no hay datos suficientes, indicarlo en vez de asignar incertidumbre cero. Separar la repetibilidad de posibles errores sistemáticos y de las diferencias respecto a WinRoddier.

## Mejoras por orden de prioridad

1. **Control de calidad.** Detectar saturación, ruido, desenfoque inadecuado y pupilas recortadas. Explicar cada aviso y señalar las zonas afectadas sin corregir los FITS originales.
2. **Procesamiento por lotes.** Proponer parejas intra/extra, permitir revisar asociaciones ambiguas y conservar resultados, parámetros y fallos por pareja.
3. **Comparador de observaciones.** Comparar noches, mapas y evolución de los modos. Comprobar antes escala, orientación, máscara, longitud de onda y selección de términos.
4. **PSF avanzada.** Añadir Strehl, FWHM, MTF, energía encerrada y perfiles radiales. Explicitar referencia ideal, unidades, muestreo y uso de Z4. No confundir el pico muestreado con un Strehl experimental.
5. **Informe científico en PDF.** Incluir datos de adquisición, autoría, versión, motor, filtros, calidad, gráficas, resultados, incertidumbres y limitaciones.

## Validación pendiente

Añadir observaciones reales no usadas en el desarrollo, en particular las ocho parejas del IAA cuando estén disponibles. Verificar por separado los resultados científicos frente a WinRoddier y la instalación, apertura, reconstrucción y exportación en cada sistema operativo.
