"""
Edición opcional de la matriz de actividad ANTES de calcular la trayectoria:
reemplaza las ventanas de alta actividad (ráfagas/picos) por un valor constante,
para poder calcular la reducción de dimensionalidad (PCA/UMAP/Isomap/LTSA/t-SNE)
usando solo la estructura de la actividad BASAL/baja — el "manifold" de baja
actividad, sin que las ráfagas grandes dominen la varianza capturada.

Esto NO afecta la señal de referencia usada para fase/coherencia/estadística por
neurona (esas siguen viendo la actividad real, sin editar) — solo afecta qué se le
da de comer a la reducción de dimensionalidad, es decir, solo la trayectoria.
"""
from __future__ import annotations
import numpy as np


def flatten_high_activity(raster, tbins, bursts, mode="baseline_median", fill_value=None):
    """
    Devuelve una COPIA del raster [neuronas x tiempo] con las ventanas de las
    ráfagas dadas "aplanadas" a un valor constante por neurona.

    Args:
        raster (np.ndarray): [n_neurons x n_time], normalmente pca_prep["raster_scaled"].
        tbins (np.ndarray): tiempos (s) de cada columna de `raster`.
        bursts (list[dict]): con 't_start'/'t_end' (s) — las ventanas a aplanar
            (típicamente salida de clustering.detect_bursts sobre la actividad
            poblacional REAL, independientemente de qué señal se use como
            referencia de fase).
        mode (str):
            'baseline_median' (default): cada neurona se aplana a SU PROPIA mediana,
                calculada sobre todos los instantes FUERA de cualquier ráfaga — un
                único nivel "de reposo" por neurona, igual en todas las ráfagas
                (así las ráfagas no aportan NADA de varianza extra a la reducción
                de dimensionalidad, quedando todas en el mismo punto).
            'pre_burst': cada ráfaga se aplana al valor de cada neurona justo antes
                de que esa ráfaga en particular comience (mantiene el nivel local
                de ese momento, en vez de un nivel global único).
            'zero': aplana todo a cero.
        fill_value (float | np.ndarray | None): si se da, se usa directamente como
            valor de relleno (escalar o un valor por neurona), ignorando `mode`.

    Returns:
        raster_edited (np.ndarray): copia editada, mismo shape que `raster`.
        flat_mask (np.ndarray bool): [n_time], True en las columnas que se aplanaron.
    """
    raster_edited = raster.copy()
    n_neurons, n_time = raster.shape
    flat_mask = np.zeros(n_time, dtype=bool)

    windows = []
    for b in bursts:
        s0, e0 = np.searchsorted(tbins, [b["t_start"], b["t_end"]])
        e0 = max(e0, s0 + 1)
        e0 = min(e0, n_time)
        if e0 > s0:
            windows.append((s0, e0))
            flat_mask[s0:e0] = True

    if fill_value is not None:
        fill = np.asarray(fill_value, dtype=float)
        fill = fill.reshape(-1, 1) if fill.ndim > 0 else np.full((n_neurons, 1), float(fill))
        for s0, e0 in windows:
            raster_edited[:, s0:e0] = fill
        return raster_edited, flat_mask

    if mode == "zero":
        for s0, e0 in windows:
            raster_edited[:, s0:e0] = 0.0

    elif mode == "baseline_median":
        baseline_mask = ~flat_mask
        baseline = np.median(raster[:, baseline_mask], axis=1) if baseline_mask.any() else np.zeros(n_neurons)
        for s0, e0 in windows:
            raster_edited[:, s0:e0] = baseline[:, None]

    elif mode == "pre_burst":
        for s0, e0 in windows:
            ref_idx = max(s0 - 1, 0)
            raster_edited[:, s0:e0] = raster[:, ref_idx][:, None]

    else:
        raise ValueError(f"mode '{mode}' no reconocido. Usa 'baseline_median', 'pre_burst' o 'zero'.")

    return raster_edited, flat_mask
