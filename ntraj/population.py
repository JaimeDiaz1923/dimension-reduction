"""
Reimplementación en Python puro (numpy/scipy/scikit-learn) del tratamiento que
Bush et al. 2023 (cibrrig.analysis.population) le dan a la matriz neuronas x tiempo:

    spikes -> raster (bineado) -> suavizado gaussiano -> escalado (sqrt) -> PCA

La única diferencia conceptual con cibrrig es que aquí, en vez de la respiración,
la señal de referencia ("population rate") se construye directamente sumando
la actividad de todas las neuronas (ver `population_rate`).
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA


def rasterize(spike_times, spike_clusters, binsize, t_start=None, t_stop=None, FR=False):
    """
    Convierte (spike_times, spike_clusters) en una matriz 2D [neuronas x tiempo]
    de conteos de spikes por bin. Equivalente a cibrrig.analysis.population.rasterize
    (que internamente usa iblutil.numerical.bincount2D).

    Returns:
        raster (np.ndarray): [n_clusters x n_bins]
        tbins (np.ndarray): bordes/centros de los bins de tiempo (inicio de cada bin)
        cbins (np.ndarray): IDs de cluster únicos, ordenados (fila i <-> cbins[i])
    """
    spike_times = np.asarray(spike_times)
    spike_clusters = np.asarray(spike_clusters)

    t_start = spike_times.min() if t_start is None else t_start
    t_stop = spike_times.max() if t_stop is None else t_stop

    n_bins = int(np.ceil((t_stop - t_start) / binsize)) + 1
    tbins = t_start + np.arange(n_bins) * binsize

    cbins = np.unique(spike_clusters)
    row_idx = np.searchsorted(cbins, spike_clusters)  # cbins está ordenado y contiene todos los clusters

    col_idx = np.floor((spike_times - t_start) / binsize).astype(int)
    valid = (col_idx >= 0) & (col_idx < n_bins)

    raster = np.zeros((len(cbins), n_bins), dtype=np.float32)  # float32: la mitad de memoria en grabaciones largas
    # Conteo de spikes por (neurona, bin): np.unique sobre el índice plano es mucho más rápido que np.add.at
    flat = row_idx[valid].astype(np.int64) * n_bins + col_idx[valid]
    cells, counts = np.unique(flat, return_counts=True)
    raster.reshape(-1)[cells] = counts

    if FR:
        raster = raster / binsize

    return raster, tbins, cbins


def smooth_raster(raster, binsize, sigma, n_jobs=1):
    """
    Suavizado gaussiano temporal del raster.

    Args:
        raster (np.ndarray): [neuronas x tiempo]
        binsize (float): tamaño de bin (s)
        sigma (float): desviación estándar del kernel gaussiano (s)
        n_jobs (int): hilos a usar (<=0 = todos los núcleos). Cada neurona se filtra de forma
            independiente, así que el resultado es idéntico al de la versión serie.
    """
    from concurrent.futures import ThreadPoolExecutor
    from .parallel import resolve_n_jobs, row_chunks

    sigma_bins = sigma / binsize
    nj = resolve_n_jobs(n_jobs)
    if nj == 1 or raster.shape[0] < 16:
        smoothed = gaussian_filter1d(raster, sigma=sigma_bins, axis=1)
    else:
        smoothed = np.empty_like(raster)
        chunks = row_chunks(raster.shape[0], nj)
        with ThreadPoolExecutor(max_workers=nj) as ex:
            list(ex.map(lambda se: gaussian_filter1d(raster[se[0]:se[1]], sigma=sigma_bins, axis=1,
                                                      output=smoothed[se[0]:se[1]]), chunks))
    smoothed[np.isnan(smoothed)] = 0
    return smoothed


def scale_raster(raster, transform="sqrt"):
    """Transformación de estabilización de varianza (sqrt, como en Bush) antes del PCA."""
    if transform == "sqrt":
        scaled = np.sqrt(raster)
        scaled[np.isinf(scaled)] = 0
        return scaled
    return raster


def preprocess_pca(spike_times, spike_clusters, binsize, sigma, transform="sqrt", n_jobs=1, **rasterize_kwargs):
    """Pipeline completo: rasterize -> smooth -> scale. Devuelve todo en un dict."""
    raster, tbins, cbins = rasterize(spike_times, spike_clusters, binsize, **rasterize_kwargs)
    raster_smoothed = smooth_raster(raster, binsize=binsize, sigma=sigma, n_jobs=n_jobs)
    raster_scaled = scale_raster(raster_smoothed, transform=transform)
    return dict(
        raster=raster,
        raster_smoothed=raster_smoothed,
        raster_scaled=raster_scaled,
        tbins=tbins,
        cbins=cbins,
    )


def _subset_raster(raster, tbins, t0, tf):
    if t0 is None:
        t0 = np.array([tbins.min()])
    if tf is None:
        tf = np.array([tbins.max()])
    t0 = np.atleast_1d(t0)
    tf = np.atleast_1d(tf)

    chunks_r, chunks_t = [], []
    for start, stop in zip(t0, tf):
        s0, sf = np.searchsorted(tbins, [start, stop])
        chunks_r.append(raster[:, s0:sf])
        chunks_t.append(tbins[s0:sf])
    return np.hstack(chunks_r), np.concatenate(chunks_t)


def project_pca(raster, tbins, ndims=20, t0=None, tf=None):
    """
    Ajusta PCA sobre el intervalo [t0, tf] (por defecto: todo el registro) y proyecta
    TODA la señal sobre esas componentes. Igual que cibrrig.analysis.population.project_pca.

    Args:
        raster (np.ndarray): [neuronas x tiempo], ya suavizado/escalado.
        tbins (np.ndarray): tiempos de cada columna.
        ndims (int): número de componentes principales a calcular.

    Returns:
        projected (np.ndarray): [tiempo x ndims]
        pca (sklearn.decomposition.PCA): objeto PCA ajustado (pca.explained_variance_ratio_, etc.)
    """
    raster_train, _ = _subset_raster(raster, tbins, t0, tf)
    pca = PCA(n_components=ndims).fit(raster_train.T)
    projected = pca.transform(raster.T)
    return projected, pca


def compute_projection_speed(X, ndims=3):
    """Velocidad euclidiana instantánea de la trayectoria en el espacio PCA (primeras `ndims` PCs)."""
    X_sub = X[:, :ndims]
    d = np.diff(X_sub, axis=0)
    speed = np.concatenate([[0.0], np.sqrt(np.sum(d ** 2, axis=1))])
    return speed


def population_rate(matrix_or_raster, sigma_s, binsize_s, mode="sum"):
    """
    Construye la señal de "actividad poblacional" (paso 1 del flujo de trabajo):
    suma (o promedio) de todas las neuronas por bin, suavizada con un kernel gaussiano.

    Esta es la señal que reemplaza a la respiración como referencia de fase/coherencia.

    Args:
        matrix_or_raster (np.ndarray): [neuronas x tiempo] (conteos por bin, no necesariamente suavizado).
        sigma_s (float): sigma del suavizado gaussiano, en segundos (p.ej. 0.05 = 50 ms).
        binsize_s (float): tamaño de bin de la matriz, en segundos.
        mode (str): "sum" (tasa poblacional total) o "mean" (tasa promedio por neurona).

    Returns:
        pop_rate (np.ndarray): señal continua 1D, longitud = n_timepoints.
    """
    agg = matrix_or_raster.sum(axis=0) if mode == "sum" else matrix_or_raster.mean(axis=0)
    sigma_bins = sigma_s / binsize_s
    pop_rate = gaussian_filter1d(agg.astype(float), sigma=sigma_bins)
    return pop_rate
