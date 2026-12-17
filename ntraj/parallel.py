"""
Utilidades mínimas de paralelismo para aprovechar los núcleos de la PC.

Las etapas paralelizadas con hilos (suavizado del raster, coherencia por neurona)
dan EXACTAMENTE el mismo resultado que la versión serie: cada fila/neurona se
calcula de forma independiente.
"""
from __future__ import annotations
import os


def resolve_n_jobs(n_jobs):
    """n_jobs <= 0 (o None) = todos los núcleos lógicos disponibles; si no, el valor dado (mínimo 1)."""
    if n_jobs is None or n_jobs <= 0:
        return max(1, os.cpu_count() or 1)
    return max(1, int(n_jobs))


def row_chunks(n_rows, n_jobs, min_chunk=8):
    """Parte n_rows filas en trozos contiguos [(inicio, fin), ...] para repartir entre hilos."""
    n_jobs = max(1, int(n_jobs))
    size = max(min_chunk, -(-n_rows // (n_jobs * 2)))  # ~2 trozos por hilo, para balancear carga
    return [(s, min(s + size, n_rows)) for s in range(0, n_rows, size)]
