"""
Carga de la matriz binaria neuronas x tiempo (salida ya procesada por Kilosort)
y utilidades para reconstruir spike_times/spike_clusters, que es el formato
que usa internamente el pipeline de Bush/cibrrig (spike_times, spike_clusters, binsize).

Formato esperado del CSV de entrada:
    - Filas = neuronas (unidades), columnas = bins de tiempo.
    - Valores binarios (0/1). Si una neurona dispara más de una vez dentro del
      mismo bin original, se recomienda que el valor sea el conteo de spikes,
      no solo 0/1 (el código soporta ambos, pero para dt muy finos usualmente es 0/1).
    - No debe incluir encabezado de índice de neurona como primera columna a menos
      que se indique con `neuron_id_col=True`.

No se asume ninguna estructura de nombres de columnas: el usuario indica el
`dt` (paso temporal entre columnas, en segundos) al llamar a `load_binary_matrix`.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from pathlib import Path


def load_binary_matrix(csv_path, dt, neuron_id_col=False, t0=0.0):
    """
    Carga la matriz binaria neuronas x tiempo desde un CSV.

    Usa numpy (no pandas) para leer el archivo, porque pandas maneja muy mal
    en memoria los CSV con cientos de miles de columnas (que es justamente
    el caso típico aquí: una columna por bin de tiempo).

    Args:
        csv_path (str | Path): ruta al CSV.
        dt (float): duración de cada bin/columna original, en segundos
            (p.ej. si el binario viene a resolución de 1 ms, dt=0.001).
        neuron_id_col (bool): si True, se asume que la primera columna del CSV
            contiene el ID de la neurona y se usa como índice (no se cuenta como bin temporal).
        t0 (float): tiempo (s) correspondiente a la primera columna. Por defecto 0.

    Returns:
        matrix (np.ndarray): [n_neurons x n_timepoints], dtype float32.
        time (np.ndarray): vector de tiempo (s) de cada columna, longitud n_timepoints.
        neuron_ids (np.ndarray): IDs de neurona (0..n_neurons-1 si no se proveen).
    """
    csv_path = Path(csv_path)

    # np.loadtxt es mucho más eficiente en memoria que pandas.read_csv para
    # archivos con muchísimas columnas (una por bin de tiempo).
    # dtype float32 (en vez de float64, el default) reduce a la mitad el uso de RAM.
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32, ndmin=2)

    if neuron_id_col:
        neuron_ids = raw[:, 0].astype(int)
        matrix = raw[:, 1:]
    else:
        neuron_ids = np.arange(raw.shape[0])
        matrix = raw

    n_neurons, n_time = matrix.shape
    time = t0 + np.arange(n_time) * dt

    if not np.all(np.isfinite(matrix)):
        n_bad = np.sum(~np.isfinite(matrix))
        raise ValueError(
            f"La matriz contiene valores no finitos ({n_bad} celdas). "
            "Revisa el CSV antes de continuar."
        )

    return matrix, time, neuron_ids


def matrix_to_spike_times(matrix, time):
    """
    Convierte la matriz binaria [neuronas x tiempo] a listas planas
    (spike_times, spike_clusters), que es el formato "evento por evento"
    usado por cibrrig.analysis.population (rasterize, preprocess_pca, etc).

    Si una celda tiene valor > 1 (múltiples spikes en el mismo bin), se generan
    ese número de eventos con el mismo timestamp (aproximación estándar cuando
    no se tiene resolución de sub-bin).

    Args:
        matrix (np.ndarray): [n_neurons x n_timepoints], valores 0/entero >=0.
        time (np.ndarray): vector de tiempo (s), longitud n_timepoints.

    Returns:
        spike_times (np.ndarray): tiempos de cada spike, ordenados.
        spike_clusters (np.ndarray): id de neurona (fila) de cada spike.
    """
    n_neurons, n_time = matrix.shape
    counts = np.rint(matrix).astype(int)
    counts[counts < 0] = 0

    neuron_idx, time_idx = np.nonzero(counts)
    reps = counts[neuron_idx, time_idx]

    spike_times = np.repeat(time[time_idx], reps)
    spike_clusters = np.repeat(neuron_idx, reps)

    order = np.argsort(spike_times, kind="mergesort")
    return spike_times[order], spike_clusters[order]


def load_respiration(csv_path, dt, t0=0.0):
    """
    Carga una señal de respiración (una sola columna) desde un CSV, para usarla
    como señal de REFERENCIA de fase/coherencia igual que en el método original
    de Bush et al. 2023 (en vez de la actividad poblacional, que es la adaptación
    de este pipeline cuando no se provee respiración).

    Args:
        csv_path (str | Path): ruta al CSV. Una sola columna de valores numéricos,
            sin encabezado, un valor por bin de tiempo.
        dt (float): duración de cada bin/fila del CSV de respiración, en segundos
            (p.ej. si viene a 50 ms, dt=0.05). Puede ser distinto al dt de la matriz
            neuronal — se realinea automáticamente por interpolación (ver resample_to_grid).
        t0 (float): tiempo (s) correspondiente a la primera fila. Por defecto 0.

    Returns:
        resp (np.ndarray): señal de respiración, 1D.
        resp_time (np.ndarray): tiempos (s) de cada muestra.
    """
    csv_path = Path(csv_path)
    resp = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    resp = np.atleast_1d(resp).ravel()
    resp_time = t0 + np.arange(len(resp)) * dt

    if not np.all(np.isfinite(resp)):
        n_bad = np.sum(~np.isfinite(resp))
        raise ValueError(f"La señal de respiración contiene {n_bad} valores no finitos.")

    return resp, resp_time


def resample_to_grid(signal, source_time, target_time):
    """
    Re-muestrea (interpolación lineal) una señal 1D desde su propia base de tiempo
    a otra base de tiempo distinta. Se usa para alinear la respiración (u otra señal
    externa de menor resolución, p.ej. 50ms) a la base de tiempo de la actividad
    neuronal. Fuera del rango cubierto por `source_time`, mantiene el valor del
    borde más cercano (comportamiento estándar de np.interp).
    """
    return np.interp(target_time, source_time, signal)


# ---------------------------------------------------------------------------
# Kilosort (spike_times.npy / spike_clusters.npy + etiquetas de Phy)
# ---------------------------------------------------------------------------
def read_sample_rate_from_params(ks_dir):
    """Lee `sample_rate` del params.py de la carpeta de Kilosort/Phy (None si no existe)."""
    params = Path(ks_dir) / "params.py"
    if params.exists():
        for line in params.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"\s*sample_rate\s*=\s*([0-9.eE+-]+)", line)
            if m:
                return float(m.group(1))
    return None


def _read_label_tsv(path, value_col):
    """Lee un TSV (cluster_id + una columna de etiqueta) -> dict {cluster_id: etiqueta_minuscula}."""
    df = pd.read_csv(path, sep="\t")
    df.columns = [str(c).strip() for c in df.columns]
    id_col = "cluster_id" if "cluster_id" in df.columns else df.columns[0]
    val_col = value_col if value_col in df.columns else df.columns[1]
    out = {}
    for cid, lab in zip(pd.to_numeric(df[id_col], errors="coerce"), df[val_col]):
        if pd.isna(cid) or pd.isna(lab):
            continue
        out[int(cid)] = str(lab).strip().lower()
    return out


def load_kilosort_good_spikes(ks_dir, fs=None, labels_tsv=None, group_tsv=None, keep=("good",)):
    """
    Carga spike_times.npy y spike_clusters.npy de Kilosort y conserva SOLO los
    spikes de neuronas etiquetadas como 'good'.

    Etiquetas: se parte de cluster_KSLabel.tsv (columnas cluster_id, KSLabel, que
    puede estar desactualizado) y se SOBREESCRIBE con cluster_group.tsv (columnas
    cluster_id, group, las etiquetas actualizadas) para los clusters que aparecen ahí.
    Los clusters que solo están en cluster_KSLabel.tsv conservan esa etiqueta; los
    que no están en ninguno de los dos archivos se descartan.

    Args:
        ks_dir: carpeta con spike_times.npy, spike_clusters.npy y los .tsv.
        fs (float | None): frecuencia de muestreo (Hz) de spike_times.npy (que viene
            en MUESTRAS). Si None: se lee de params.py; si no existe, 30000.
        labels_tsv, group_tsv: rutas alternativas si los .tsv están en otro lado.

    Returns:
        spike_times (np.ndarray): tiempos (s) de los spikes de neuronas 'good'.
        spike_clusters (np.ndarray): índice compacto 0..n_neuronas-1 de cada spike.
        cluster_ids (np.ndarray): id ORIGINAL de Kilosort de cada índice compacto.
        info (dict): conteos y la frecuencia de muestreo usada.
    """
    ks_dir = Path(ks_dir)
    st = np.load(ks_dir / "spike_times.npy").ravel()
    sc = np.load(ks_dir / "spike_clusters.npy").ravel()
    if len(st) != len(sc):
        raise ValueError(f"spike_times.npy ({len(st)}) y spike_clusters.npy ({len(sc)}) tienen distinto largo.")

    fs_source = "argumento --ks_fs"
    if fs is None:
        fs = read_sample_rate_from_params(ks_dir)
        fs_source = "params.py"
        if fs is None:
            fs, fs_source = 30000.0, "valor por defecto"

    labels_path = Path(labels_tsv) if labels_tsv else ks_dir / "cluster_KSLabel.tsv"
    group_path = Path(group_tsv) if group_tsv else ks_dir / "cluster_group.tsv"
    final = _read_label_tsv(labels_path, "KSLabel") if labels_path.exists() else {}
    if not final:
        print(f"      Aviso: no se encontró/leyó {labels_path.name}; solo se usarán las etiquetas de cluster_group.tsv.")
    group = _read_label_tsv(group_path, "group") if group_path.exists() else {}
    if not group:
        print(f"      Aviso: no se encontró/leyó {group_path.name}; se usan solo las etiquetas de cluster_KSLabel.tsv.")
    n_changed = sum(1 for k, v in group.items() if final.get(k) != v)
    final.update(group)

    good_ids = np.array(sorted(k for k, v in final.items() if v in keep), dtype=np.int64)
    present = np.unique(sc)
    n_unlabeled = int(np.sum(~np.isin(present, np.array(list(final.keys()), dtype=np.int64))))

    mask = np.isin(sc, good_ids)
    spike_times = st[mask].astype(np.float64) / float(fs)
    spike_clusters = np.searchsorted(good_ids, sc[mask])

    info = dict(
        fs=float(fs), fs_source=fs_source, n_clusters_present=int(len(present)),
        n_good=int(len(np.intersect1d(good_ids, present))), n_labels_updated=int(n_changed),
        n_unlabeled=n_unlabeled, n_spikes_total=int(len(st)), n_spikes_good=int(mask.sum()),
    )
    return spike_times, spike_clusters, good_ids, info


# ---------------------------------------------------------------------------
# Eventos (archivo .evt) y ventanas de tiempo
# ---------------------------------------------------------------------------
_EXP_WITHOUT_E = re.compile(r"^([+-]?\d+(?:\.\d+)?)([+-]\d+)$")


def _parse_float_tolerant(token):
    """float() que también acepta '1.02+05' (exponente sin la 'e') como 1.02e+05."""
    try:
        return float(token)
    except ValueError:
        m = _EXP_WITHOUT_E.match(token)
        if m:
            return float(m.group(1) + "e" + m.group(2))
        raise


def load_events(path, unit="ms", fs=None):
    """
    Lee los tiempos de evento (primera columna) de un archivo de texto (p.ej.
    Fer257_g0_t0.nidq.evt.op1) y los convierte a SEGUNDOS.

    Args:
        unit (str): unidad de la primera columna: 'ms' (default), 's' o 'samples'.
        fs (float | None): frecuencia de muestreo, necesaria solo si unit='samples'.
    """
    times = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            try:
                times.append(_parse_float_tolerant(tokens[0]))
            except ValueError:
                continue  # encabezados u otras líneas no numéricas
    if not times:
        raise ValueError(f"No se pudo leer ningún tiempo de evento en {path}")
    t = np.asarray(times, dtype=float)
    if unit == "ms":
        return t / 1000.0
    if unit == "samples":
        if not fs:
            raise ValueError("unit='samples' requiere indicar la frecuencia de muestreo (--ks_fs).")
        return t / float(fs)
    return t


def make_event_windows(events_s, before, after, t_min, t_max, select=None):
    """
    Construye una ventana [evento - before, evento + after] por cada evento,
    recortada al rango de datos [t_min, t_max].

    Args:
        select (iterable[int] | None): índices de evento (1-based) a conservar; None = todos.

    Returns:
        windows (list[dict]): idx (1-based), t_event, t0, tf (todo en segundos).
        skipped (list[int]): índices (1-based) de eventos fuera del rango de datos.
    """
    windows, skipped = [], []
    chosen = None if select is None else set(int(i) for i in select)
    for k, te in enumerate(events_s, start=1):
        if chosen is not None and k not in chosen:
            continue
        t0, tf = max(t_min, te - before), min(t_max, te + after)
        if te < t_min or te > t_max or tf <= t0:
            skipped.append(k)
            continue
        windows.append(dict(idx=k, t_event=float(te), t0=float(t0), tf=float(tf)))
    return windows, skipped
