# LET'S BANKRUPT MARVEL

![Animación pixel art inspirada en Loki, café y una terminal](../../assets/loki-pixel-motion.svg)

### CinemaRestore AI — Los píxeles contraatacan.

**Marvel tiene miles de millones. Nosotros tenemos Python, matemáticas, IA, café y absolutamente nada de paciencia.**

[English](../../README.md) · [فارسی](README.fa.md) · [Deutsch](README.de.md) · **Español**

**Estado del repositorio:** vista previa de investigación con módulos centrales de Python, control de fase, plan de tareas e informes. Los datos, pesos y el archivo completo aún no están publicados.

> Hollywood tiene granjas de renderizado. Nosotros tenemos una terminal, una cantidad sospechosa de cafeína y un problema personal con los píxeles borrosos.

Ellos tienen estudios enteros, miles de especialistas, contratos multimillonarios y superordenadores. Nosotros tenemos Python, matemáticas, IA, café, una GPU en cuidados intensivos y una confianza sin respaldo financiero alguno.

Desde nuestro punto de vista, la competencia es perfectamente justa.

## Últimos avances — prototipo PLVR

Se añadieron la [fusión robusta](../../neural/plvr_fusion.py) de hasta 20 observaciones previamente alineadas y los [controles sintéticos](../../benchmark/motion_inverse_controls.py). Cinco pruebas unitarias locales superadas. [Progreso y pasos pendientes](../PLVR_PROGRESS.md). No demuestra detalle auténtico de 720p.

**Nuevo avance:** [selección de evidencia dentro de cada plano y fusión por bloques](../../neural/plvr_evidence.py), eliminación de duplicados exactos, hasta 20 fotogramas y mapa de índices originales. [Cinco nuevas pruebas locales](../../tests/test_plvr_evidence.py) superadas; aún no se ha medido una mejora de calidad ni de VRAM.

## Objetivos de investigación precisos

No se trata solo de aumentar la resolución: recuperar detalles respaldados por evidencia a 2×, conservar la estabilidad temporal, restaurar selectivamente, registrar la incertidumbre y comparar de forma reproducible con referencias sólidas. [Arquitectura y criterios de aceptación](../RESEARCH_GOALS.md) (inglés). La animación muestra una meta, no un benchmark en directo.

## ¿Por qué este proyecto?

Por lo visto, Hollywood tiene presupuesto para todo menos para estrenar sus películas antes. Cuando desaparece un píxel, Marvel probablemente convoca una reunión. Nosotros escribimos otro algoritmo.

Porque esperar es aburrido. Porque un fotograma borroso puede contener más información de la que parece. Y porque investigar no debería requerir un presupuesto multimillonario.

CinemaRestore AI investiga la restauración de vídeos degradados, incluidas grabaciones autorizadas de pantallas de cine. La meta inicial es pasar de 360p a 720p con fidelidad, no solo nitidez aparente. Queremos transformar la restauración de vídeo; las pruebas decidirán si estamos ante una revolución. El nombre del repositorio es una broma satírica.

## Nuestra filosofía

- Recuperar antes de generar; el vídeo original es la evidencia.
- Un fotograma no es una isla: otros pueden contener información complementaria.
- El consenso de modelos es una pista, no una prueba.
- Reparar solo las regiones dañadas y preservar geometría, color y movimiento fiables.
- Distinguir detalles observados, recuperados y estimados.
- Si una referencia sencilla supera al modelo complejo, el modelo vuelve al laboratorio.

## Hollywood contra nosotros

| Recursos | Hollywood | Nosotros |
|---|---|---|
| Presupuesto | Miles de millones | Mejor no preguntar por el saldo |
| Infraestructura | Granjas de renderizado | Portátil bajo presión |
| Inversores | Grandes empresas | La cafetería del barrio |
| Paciencia | Años | Aproximadamente cero |
| Plan B | Aumentar el presupuesto | Aumentar los bucles de Python |
| Confianza | Alta | Financieramente injustificable |

Por desgracia, nuestra GPU no tiene derecho a voto.

## Arquitectura de investigación propuesta

| Área | Método |
|---|---|
| Reconstrucción multiframe | Hasta 20 observaciones alineadas por región; fusión robusta y análisis de discrepancias |
| Estructura | Varios detectores de bordes, consenso suave y corrección entre capas |
| Capas | Geometría, color, iluminación y textura con preservación de la evidencia original |
| Referencias | Selección y sustitución según mejoras medibles |
| Banco de texturas | Priorizar el mismo objeto del mismo vídeo y limitar la transferencia externa |
| Memoria temporal | Procesamiento bidireccional, oclusiones, reinicio adaptativo y residuos |
| Refinamiento generativo | Opcional y localizado en regiones inciertas |
| Verificación | Redegradación, procedencia, incertidumbre y reversión de errores |
| Conocimiento semántico | Referencias autorizadas y descripciones públicas como hipótesis, no como verdad visual |

No todos los bloques están implementados. Véase el [diagrama de la versión inglesa](../../README.md#the-research-architecture).

## Inspiración científica

[Google Multi-frame SR](https://research.google/pubs/handheld-multi-frame-super-resolution/), [BasicVSR++](https://github.com/ckkelvinchan/BasicVSR_PlusPlus), [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR), [VRT](https://github.com/JingyunLiang/VRT), [SeedVR](https://github.com/ByteDance-Seed/SeedVR), [Upscale-A-Video](https://arxiv.org/abs/2312.06640), [EdgeConnect](https://github.com/knazeri/edge-connect), [SRNTT](https://github.com/ZZUTK/SRNTT) y [NVIDIA RTX Video SDK](https://developer.nvidia.com/rtx-video-sdk). Son fuentes de inspiración, no una lista de dependencias totalmente integradas.

## Datos, no humo

Estado del archivo: 1 de diciembre de 2026. El piloto de detalle evaluó 20 clips sintéticos, 120 fotogramas, referencias nativas de 720p y métricas de luminancia. No se evaluó una película completa de cine.

| Método | PSNR ↑ | SSIM ↑ | Error de alta frecuencia ↓ | Error temporal ↓ |
|---|---:|---:|---:|---:|
| Bicubic | 26.062 | 0.7511 | 8.118 | 12.695 |
| Fusión multiframe alineada | **26.426** | **0.7853** | **7.500** | **11.637** |
| Fusión CNN experimental completa | 26.231 | 0.7546 | 8.113 | 12.478 |

La fusión alineada mejoró 0,364 dB frente a Bicubic. El experimento inverso posterior, en nueve clips, quedó 0,261 dB por debajo del método alineado anterior y se rechazó para producción. Una salida de 720p no demuestra que se hayan recuperado detalles reales de 720p. PLVR aún no está completamente integrado.

En el plan existente de 32 tareas, T01–T04 superaron sus criterios registrados; T05 está bloqueada, T06 no superó la evaluación y T07–T32 siguen pendientes.

## Empezar y contribuir

Abre el repositorio en VS Code. Usa Python 3.12 y las instrucciones de [Getting started](../../README.md#getting-started) para ejecutar el control sintético. El [plan de tareas](../../CinemaRestore_Neural_Restoration_Taskbook_FA.md) y el [último informe](../../README-motion-inverse.fa.md) documentan los experimentos archivados; la reproducción completa requiere archivos adicionales.

Elige un problema, formula una hipótesis comprobable en un Issue, aísla el experimento y compáralo con la referencia más sólida en los mismos datos. Publica también los fallos, el tiempo de ejecución y el consumo de memoria. Las estrellas son bienvenidas. Las pruebas son mejores.

## Derechos e independencia

Usa exclusivamente material propio, autorizado o con una licencia adecuada. No subas ni distribuyas grabaciones no autorizadas ni películas filtradas. Verifica las licencias de código, modelos y datos externos. No se identificó una licencia general de código en el archivo suministrado: elige una antes de presentarlo como software de código abierto con licencia. No existe afiliación con Marvel, Disney ni NVIDIA. El nombre es satírico.

## Un mensaje para Marvel

Tenéis miles de millones, miles de empleados y granjas de renderizado enteras. Nosotros tenemos GitHub, café, una GPU agonizante y absolutamente nada que perder.

Habéis subestimado la combinación más peligrosa de Internet: programadores aburridos, demasiado tiempo libre y una confianza desmedida.

**Quedaos con vuestros millones. Nosotros nos quedamos con nuestros algoritmos.**

**Nos vemos en los benchmarks. No en la taquilla.**

*Querido Marvel: no es nada personal. Vuestro calendario de estrenos simplemente sacó de quicio a los programadores equivocados.*

**Menos espera. Más investigación. Menos píxeles borrosos. Hollywood, tranquilo: nuestra GPU ya se está sobrecalentando.**