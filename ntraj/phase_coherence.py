"""
Fase instantánea (Hilbert), coherencia espectral, asignación de fase a spikes
y estadística circular (fase preferente, vector strength / R).

Bush et al. usan Chronux (MATLAB) para la coherencia multitaper. Aquí se usa
scipy.signal.coherence (Welch, promediado de periodogramas), que estima el
mismo objeto matemático (coherencia magnitud-cuadrado entre dos señales en
función de la frecuencia) con una técnica distinta pero estándar y sin
dependencias de MATLAB. Si en algún momento se requiere multitaper real,
se puede sustituir por la librería `mne` o `nitime` sin cambiar la interfaz
de estas funciones.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import hilbert, coherence as _scipy_coherence, butter, filtfilt


def bandpass_filter(signal, fs, low, high, order=4):
    """Filtro pasa-banda Butterworth zero-phase, útil para aislar el ritmo
    dominante de la actividad poblacional antes de extraer la fase de Hilbert."""
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def dominant_frequency(signal, fs, f_min=0.1, f_max=None):
    """
    Estima la frecuencia dominante de la señal de actividad poblacional
    (útil para elegir automáticamente la banda del filtro pasa-banda antes de Hilbert).
    """
    from scipy.signal import welch

    f_max = f_max or fs / 2
    freqs, psd = welch(signal, fs=fs, nperseg=min(len(signal), int(fs * 10)))
    mask = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(mask):
        raise ValueError("No hay frecuencias válidas en el rango solicitado.")
    return freqs[mask][np.argmax(psd[mask])]


def instantaneous_phase(signal, fs, bandpass=None, f_min=0.5, f_max=None, auto_band_width=0.75):
    """
    Calcula la fase instantánea de la señal de referencia mediante la Transformada de Hilbert.

    Args:
        signal (np.ndarray): señal de referencia (p.ej. population_rate), 1D.
        fs (float): frecuencia de muestreo (1/binsize) en Hz.
        bandpass (tuple | None): (low, high) en Hz para pre-filtrar antes de Hilbert.
            Si es None, se estima automáticamente la frecuencia dominante y se usa
            una banda +-`auto_band_width` * f_dom alrededor de ella.
        f_min, f_max: límites usados solo si bandpass=None, para restringir la búsqueda
            de la frecuencia dominante.

    Returns:
        phase (np.ndarray): fase instantánea en radianes, en (-pi, pi], misma longitud que `signal`.
        analytic (np.ndarray): señal analítica compleja (por si se necesita la envolvente/amplitud).
        band_used (tuple): banda (low, high) efectivamente usada para el filtro.
    """
    if bandpass is None:
        f_dom = dominant_frequency(signal, fs, f_min=f_min, f_max=f_max)
        low = max(f_min, f_dom * (1 - auto_band_width))
        high = min(fs / 2 * 0.98, f_dom * (1 + auto_band_width))
        bandpass = (low, high)

    filtered = bandpass_filter(signal - signal.mean(), fs, bandpass[0], bandpass[1])
    analytic = hilbert(filtered)
    phase = np.angle(analytic)
    return phase, analytic, bandpass


def spectral_coherence(x, y, fs, nperseg=None, noverlap=None):
    """
    Coherencia espectral (magnitud al cuadrado) entre dos señales continuas
    (p.ej. tasa de disparo de una neurona vs. la actividad poblacional de referencia).

    Returns:
        freqs (np.ndarray), coh (np.ndarray) en [0,1]
    """
    nperseg = nperseg or min(len(x), 4096)
    freqs, coh = _scipy_coherence(x, y, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return freqs, coh


def population_coherence(raster_smoothed, pop_rate, fs, band=None, nperseg=None, n_jobs=1):
    """
    Calcula la coherencia de cada neurona (fila del raster suavizado) contra la
    señal de referencia, y opcionalmente resume la coherencia promedio dentro de
    una banda de frecuencia (p.ej. la banda usada para la fase de Hilbert).

    Mismo resultado que llamar a scipy.signal.coherence neurona por neurona, pero el
    espectro de la referencia se calcula UNA sola vez y las neuronas se reparten
    entre `n_jobs` hilos (<=0 = todos los núcleos).

    Returns:
        freqs (np.ndarray)
        coh_matrix (np.ndarray): [n_neurons x n_freqs]
        band_coh (np.ndarray | None): coherencia promedio en `band` por neurona, si band no es None.
    """
    from concurrent.futures import ThreadPoolExecutor
    from scipy.signal import welch, csd
    from .parallel import resolve_n_jobs

    y = np.asarray(pop_rate, dtype=float)
    nper = nperseg or min(len(y), 4096)
    freqs, Pyy = welch(y, fs=fs, nperseg=nper)

    def _one(i):
        x = np.asarray(raster_smoothed[i], dtype=float)
        _, Pxx = welch(x, fs=fs, nperseg=nper)
        _, Pxy = csd(x, y, fs=fs, nperseg=nper)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.abs(Pxy) ** 2 / Pxx / Pyy

    n_neurons = raster_smoothed.shape[0]
    nj = resolve_n_jobs(n_jobs)
    if nj == 1:
        rows = [_one(i) for i in range(n_neurons)]
    else:
        with ThreadPoolExecutor(max_workers=nj) as ex:
            rows = list(ex.map(_one, range(n_neurons)))
    coh_matrix = np.vstack(rows)

    band_coh = None
    if band is not None:
        mask = (freqs >= band[0]) & (freqs <= band[1])
        band_coh = coh_matrix[:, mask].mean(axis=1)

    return freqs, coh_matrix, band_coh


def assign_spike_phase(spike_times, phase, phase_t):
    """
    Interpola la fase de referencia en el instante exacto de cada spike.

    Para evitar artefactos de la discontinuidad +-pi de la fase, se interpolan
    por separado el coseno y el seno de la fase (que sí son continuos) y luego
    se recompone el ángulo con arctan2.

    Args:
        spike_times (np.ndarray): tiempos de los spikes (de una o varias neuronas).
        phase (np.ndarray): fase de referencia en radianes.
        phase_t (np.ndarray): base de tiempo de `phase` (mismo largo).

    Returns:
        spike_phase (np.ndarray): fase asignada a cada spike, en radianes (-pi, pi].
    """
    cos_i = np.interp(spike_times, phase_t, np.cos(phase))
    sin_i = np.interp(spike_times, phase_t, np.sin(phase))
    return np.arctan2(sin_i, cos_i)


def circular_stats(phases):
    """
    Estadística circular estándar de un conjunto de ángulos (radianes):
    fase media preferente y vector strength (R, equivalente al "resultant
    vector length" de Rayleigh; R=0 => sin modulación, R=1 => modulación perfecta).

    También devuelve el p-valor del test de Rayleigh (uniformidad circular).

    Returns:
        dict con: mean_phase (rad), R (float 0-1), n (int), rayleigh_p (float)
    """
    phases = np.asarray(phases)
    n = phases.size
    if n == 0:
        return dict(mean_phase=np.nan, R=np.nan, n=0, rayleigh_p=np.nan)

    C = np.mean(np.cos(phases))
    S = np.mean(np.sin(phases))
    R = np.hypot(C, S)
    mean_phase = np.arctan2(S, C)

    # Test de Rayleigh (aprox. estándar, Zar 1999 / Fisher 1993)
    z = n * R ** 2
    rayleigh_p = np.exp(-z) * (
        1 + (2 * z - z ** 2) / (4 * n) - (24 * z - 132 * z ** 2 + 76 * z ** 3 - 9 * z ** 4) / (288 * n ** 2)
    )
    rayleigh_p = float(np.clip(rayleigh_p, 0, 1))

    return dict(mean_phase=float(mean_phase), R=float(R), n=int(n), rayleigh_p=rayleigh_p)


def per_neuron_phase_stats(spike_times, spike_clusters, phase, phase_t, cluster_ids=None):
    """
    Aplica assign_spike_phase + circular_stats a cada neurona por separado.

    La fase se asigna a TODOS los spikes de una vez y luego se agrupa por neurona
    (ordenando por cluster), en vez de recorrer todos los spikes una vez por neurona:
    mismo resultado, muchísimo más rápido con millones de spikes.

    Returns:
        pandas.DataFrame indexado por neurona, con columnas:
        mean_phase, R, n_spikes, rayleigh_p
    """
    import pandas as pd

    if cluster_ids is None:
        cluster_ids = np.unique(spike_clusters)
    cluster_ids = np.asarray(cluster_ids)

    all_phases = assign_spike_phase(spike_times, phase, phase_t)
    order = np.argsort(spike_clusters, kind="stable")
    sc_sorted = np.asarray(spike_clusters)[order]
    ph_sorted = all_phases[order]
    lo = np.searchsorted(sc_sorted, cluster_ids, side="left")
    hi = np.searchsorted(sc_sorted, cluster_ids, side="right")

    rows = []
    for cid, a, b in zip(cluster_ids, lo, hi):
        stats = circular_stats(ph_sorted[a:b])
        stats["neuron_id"] = cid
        rows.append(stats)

    df = pd.DataFrame(rows).set_index("neuron_id")
    df = df.rename(columns={"n": "n_spikes"})
    return df[["mean_phase", "R", "n_spikes", "rayleigh_p"]]
