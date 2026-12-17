"""
ntraj: réplica en Python del tratamiento de matrices neuronales de Bush et al. 2023
(Nat Neurosci, https://www.nature.com/articles/s41593-023-01520-3) y del repositorio
cibrrig (https://github.com/nbush257/cibrrig), adaptado para usar como señal de
referencia la ACTIVIDAD POBLACIONAL (en vez de la respiración).

Módulos:
    io_utils         -> carga y rebineo de la matriz neuronas x tiempo
    population        -> raster, suavizado, escalado y PCA (equivalente a cibrrig.analysis.population)
    phase_coherence  -> fase de Hilbert, coherencia espectral, asignación de fase a spikes, estadística circular
    animate           -> animación 3D de la trayectoria en espacio PCA coloreada por fase
"""
