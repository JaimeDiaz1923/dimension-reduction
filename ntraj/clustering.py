"""
Detección de ciclos individuales de la trayectoria (uno por vuelta del ritmo
poblacional, delimitados por los reinicios de fase), y agrupamiento de esos
ciclos en "familias" según la similitud de su FORMA en el espacio PCA.

Flujo recomendado (igual que un análisis jerárquico clásico en MATLAB con
`linkage`/`dendrogram`/`cluster`):
    1. segment_cycles          -> detecta cada ciclo/vuelta
    2. resample_cycles         -> normaliza cada ciclo a N puntos comparables
    3. build_linkage           -> arbol jerárquico (Ward) de similitud de forma
    4. [inspeccionar el dendrograma y decidir cuántas familias hay]
    5. labels_from_linkage     -> corta el árbol en el número de familias elegido
"""
from __future__ import annotations
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


def segment_cycles(phase, tbins, min_len=5):
    """
    Encuentra los índices de inicio/fin de cada ciclo, definidos por los
    reinicios de la fase de referencia (+pi -> -pi).

    Args:
        phase (np.ndarray): fase de referencia (rad), en la MISMA base de tiempo
            que la proyección PCA que se va a segmentar (usar phase_on_pca_t).
        tbins (np.ndarray): tiempos correspondientes a `phase`.
        min_len (int): descarta ciclos con menos de `min_len` muestras (ruido/artefactos).

    Returns:
        list[dict]: cada uno con 'start_idx', 'end_idx' (exclusivo), 't_start', 't_end'.
    """
    d = np.diff(phase)
    reset_idx = np.where(d < -np.pi)[0] + 1  # índice donde empieza el nuevo ciclo

    boundaries = np.concatenate([[0], reset_idx, [len(phase)]])
    cycles = []
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        if e - s >= min_len:
            cycles.append(dict(start_idx=int(s), end_idx=int(e), t_start=float(tbins[s]), t_end=float(tbins[e - 1])))
    return cycles


def detect_bursts(pop_rate, pop_tbins, threshold_frac=0.5, baseline_percentile=20,
                   min_distance_s=0.3, min_duration_s=0.05,
                   min_peak_height=None, min_peak_frac_of_max=None):
    """
    Detecta ráfagas (bursts) individuales en la señal de actividad poblacional,
    delimitadas por su SUBIDA y BAJADA (a diferencia de segment_cycles, que usa
    el ciclo completo de fase a fase, incluyendo el valle basal entre ráfagas).

    Método: se ubican picos candidatos (scipy.signal.find_peaks), y para cada uno
    se camina hacia atrás/adelante desde el pico hasta que la señal cae por debajo
    de un umbral relativo (`baseline + threshold_frac * (pico - baseline)`). Eso
    marca el inicio (subida) y el fin (bajada) de la ráfaga.

    IMPORTANTE: `threshold_frac` es relativo a la ALTURA PROPIA de cada pico (sobre
    el basal), así que por sí solo NO distingue un pico grande real de un rebote de
    ruido pequeño — ambos "cruzan su propio 50%" igual de fácil. Para descartar
    rebotes de ruido de baja amplitud (que no llegan a ser una ráfaga real), usa
    `min_peak_height` o `min_peak_frac_of_max`, que sí comparan contra la escala
    GLOBAL de la señal.

    Args:
        pop_rate (np.ndarray): señal de referencia (actividad poblacional o respiración).
        pop_tbins (np.ndarray): tiempos (s) de cada muestra de pop_rate.
        threshold_frac (float): 0-1, qué tan abajo del pico (relativo a su propia
            altura) se considera "fin de la ráfaga". 0.5 = media altura (por defecto).
        baseline_percentile (float): percentil de toda la señal usado como "basal".
        min_distance_s (float): distancia mínima (s) entre picos, para no detectar
            el mismo burst dos veces.
        min_duration_s (float): descarta ráfagas más cortas que esto (ruido).
        min_peak_height (float | None): altura MÍNIMA ABSOLUTA que debe alcanzar el
            pico (en las unidades de `pop_rate`) para contar como ráfaga real. Picos
            más bajos que esto se descartan sin importar su forma. None = sin filtro.
        min_peak_frac_of_max (float | None): alternativa más cómoda a min_peak_height:
            fracción (0-1) del pico MÁS ALTO de toda la grabación. P.ej. 0.3 descarta
            cualquier pico que no llegue al 30% de la altura del pico más grande que
            tengas. Si se dan ambos, se usa el más estricto (el mayor de los dos).

    Returns:
        list[dict]: cada uno con 'start_idx', 'end_idx' (exclusivo, en la base de
            tiempo de pop_tbins), 't_start', 't_end', 'peak_idx'.
    """
    from scipy.signal import find_peaks

    dt = pop_tbins[1] - pop_tbins[0]
    baseline = np.percentile(pop_rate, baseline_percentile)
    min_distance = max(1, int(round(min_distance_s / dt)))

    effective_min_height = min_peak_height
    if min_peak_frac_of_max is not None:
        candidate = min_peak_frac_of_max * np.max(pop_rate)
        effective_min_height = candidate if effective_min_height is None else max(effective_min_height, candidate)

    peak_idx, _ = find_peaks(pop_rate, distance=min_distance)
    n = len(pop_rate)
    bursts = []
    for pk in peak_idx:
        peak_val = pop_rate[pk]

        if effective_min_height is not None and peak_val < effective_min_height:
            continue  # pico demasiado bajo en términos absolutos: probablemente ruido

        thresh = baseline + threshold_frac * (peak_val - baseline)
        if peak_val <= thresh:
            continue

        i = pk
        while i > 0 and pop_rate[i - 1] > thresh:
            i -= 1
        j = pk
        while j < n - 1 and pop_rate[j + 1] > thresh:
            j += 1
        end_idx = j + 1  # exclusivo

        if (end_idx - i) * dt >= min_duration_s:
            bursts.append(dict(start_idx=int(i), end_idx=int(end_idx),
                                t_start=float(pop_tbins[i]), t_end=float(pop_tbins[end_idx - 1]),
                                peak_idx=int(pk)))

    # Fusiona ráfagas solapadas (picos muy cercanos cuyas "faldas" se tocan)
    bursts.sort(key=lambda b: b["start_idx"])
    merged = []
    for b in bursts:
        if merged and b["start_idx"] <= merged[-1]["end_idx"]:
            merged[-1]["end_idx"] = max(merged[-1]["end_idx"], b["end_idx"])
            merged[-1]["t_end"] = float(pop_tbins[merged[-1]["end_idx"] - 1])
        else:
            merged.append(dict(b))
    return merged


def map_segments_to_index(segments, target_tbins):
    """
    Traduce una lista de segmentos definidos por tiempo (t_start/t_end, p.ej. salida
    de detect_bursts sobre pop_tbins) a índices en OTRA base de tiempo (típicamente
    pca_tbins, para poder extraer directamente de la proyección PCA).
    """
    mapped = []
    for s in segments:
        s0, e0 = np.searchsorted(target_tbins, [s["t_start"], s["t_end"]])
        e0 = max(e0, s0 + 1)
        if e0 <= len(target_tbins):
            mapped.append(dict(start_idx=int(s0), end_idx=int(e0),
                                t_start=float(target_tbins[s0]), t_end=float(target_tbins[e0 - 1])))
    return mapped


def compute_arclengths(projection, cycles, dims):
    """
    Longitud de arco (distancia total recorrida en el espacio proyectado) de cada
    ciclo/ráfaga, usando solo las dimensiones en `dims`. Sirve para detectar y
    descartar ciclos degenerados (que apenas se mueven, "casi un solo punto"),
    los cuales de otro modo pueden terminar formando su propia familia espuria.
    """
    dims = list(dims)
    lengths = np.zeros(len(cycles))
    for i, c in enumerate(cycles):
        coords = projection[c["start_idx"]:c["end_idx"]][:, dims]
        if len(coords) > 1:
            d = np.diff(coords, axis=0)
            lengths[i] = np.sum(np.sqrt((d ** 2).sum(axis=1)))
    return lengths


def compute_loop_areas(projection, cycles, dims):
    """
    Área encerrada por cada ciclo/ráfaga, cerrando la curva con una recta del
    último punto al primero (fórmula del área vectorial de un polígono cerrado).

    Para 3 dimensiones se usa la magnitud del área vectorial: coincide con el área
    real si la curva es plana, y en una curva no plana equivale al área de su
    proyección sobre el plano que más área le da. Para 2 dimensiones es el área
    clásica (fórmula del cordón de zapatos).

    Es más informativa para ciclos de fase completos (que casi se cierran solos)
    que para ráfagas cortas (arcos abiertos subida-bajada), donde representa el
    área entre el arco y su cuerda.

    Returns:
        np.ndarray [n_cycles], área de cada segmento (unidades de la proyección al cuadrado).
    """
    dims = list(dims)
    areas = np.zeros(len(cycles))
    for i, c in enumerate(cycles):
        coords = projection[c["start_idx"]:c["end_idx"]][:, dims]
        if len(coords) < 3:
            continue
        pts = np.zeros((len(coords), 3))
        pts[:, :min(3, len(dims))] = coords[:, :3]
        nxt = np.roll(pts, -1, axis=0)
        areas[i] = 0.5 * np.linalg.norm(np.cross(pts, nxt).sum(axis=0))
    return areas


def filter_short_cycles(cycles, arclengths, min_arclength=None, min_arclength_frac=0.1):
    """
    Descarta ciclos/ráfagas cuya longitud de arco es menor al umbral dado, antes
    de re-muestrear y agrupar en familias.

    Args:
        cycles (list[dict]): salida de segment_cycles / map_segments_to_index.
        arclengths (np.ndarray): salida de compute_arclengths (mismo orden que cycles).
        min_arclength (float | None): umbral absoluto (mismas unidades que la
            proyección PCA/UMAP/etc). Si None, se calcula automáticamente como
            `min_arclength_frac` * la mediana de todas las longitudes de arco.
        min_arclength_frac (float): fracción de la mediana usada si min_arclength es None.

    Returns:
        cycles_filtrados (list[dict]), mask (np.ndarray bool, mismo largo que `cycles`
            original), umbral_usado (float)
    """
    if min_arclength is None:
        median_len = float(np.median(arclengths)) if len(arclengths) else 0.0
        min_arclength = min_arclength_frac * median_len
    mask = arclengths >= min_arclength
    filtered = [c for c, m in zip(cycles, mask) if m]
    return filtered, mask, float(min_arclength)


def label_time_axis(tbins, cycles, labels):
    """
    Asigna, a cada muestra de `tbins`, la familia del ciclo/ráfaga al que pertenece
    (según el traslape real de tiempos, t_start/t_end de cada ciclo), o -1 si ese
    instante no cae dentro de ningún ciclo clasificado (p.ej. valles entre ráfagas,
    o ciclos descartados por longitud de arco mínima).

    Útil para colorear cualquier señal (p.ej. la actividad poblacional o la
    respiración) según a qué familia corresponde cada momento.
    """
    time_labels = np.full(len(tbins), -1, dtype=int)
    for c, lab in zip(cycles, labels):
        s0, e0 = np.searchsorted(tbins, [c["t_start"], c["t_end"]])
        e0 = max(e0, s0 + 1)
        time_labels[s0:min(e0, len(tbins))] = lab
    return time_labels


def _resample_by_arclength(coords, n_points):
    """Re-muestrea una curva [n x d] a n_points equidistantes en longitud de arco."""
    d = np.diff(coords, axis=0)
    seg_len = np.sqrt((d ** 2).sum(axis=1))
    arc = np.concatenate([[0], np.cumsum(seg_len)])
    if arc[-1] == 0:  # curva degenerada (todo el mismo punto)
        return np.tile(coords[0], (n_points, 1))
    arc_norm = arc / arc[-1]
    target = np.linspace(0, 1, n_points)
    out = np.column_stack([np.interp(target, arc_norm, coords[:, k]) for k in range(coords.shape[1])])
    return out


def _resample_by_time(coords, n_points):
    """
    Re-muestrea una curva [n x d] a n_points equidistantes en TIEMPO normalizado
    (0 a 1 según su posición temporal, no según distancia recorrida). A diferencia
    de _resample_by_arclength, esto SÍ preserva diferencias de velocidad dentro de
    la ráfaga, pero normaliza la duración total para poder comparar ráfagas cortas
    y largas como si "duraran lo mismo".
    """
    n = coords.shape[0]
    if n == 1:
        return np.tile(coords[0], (n_points, 1))
    src = np.linspace(0, 1, n)
    target = np.linspace(0, 1, n_points)
    return np.column_stack([np.interp(target, src, coords[:, k]) for k in range(coords.shape[1])])


def resample_cycles(projection, cycles, dims, n_points=50, method="arclength"):
    """
    Re-muestrea cada segmento (ciclo o ráfaga) a `n_points` puntos, usando solo
    las dimensiones PCA en `dims`.

    Args:
        method (str): 'arclength' (por defecto, usado para ciclos de fase completos:
            compara forma pura, independiente de la velocidad de recorrido) o
            'time' (recomendado para ráfagas recortadas por subida/bajada: normaliza
            la DURACIÓN de cada ráfaga a la misma longitud, preservando diferencias
            de velocidad/dinámica dentro de ella).

    Returns:
        np.ndarray [n_cycles x n_points x len(dims)]
    """
    dims = list(dims)
    out = np.zeros((len(cycles), n_points, len(dims)))
    for i, c in enumerate(cycles):
        coords = projection[c["start_idx"]:c["end_idx"]][:, dims]
        out[i] = _resample_by_time(coords, n_points) if method == "time" else _resample_by_arclength(coords, n_points)
    return out


def _flatten_features(resampled, center=True, normalize_scale=False):
    """
    Convierte los ciclos re-muestreados [n_cycles x n_points x n_dims] en una
    matriz de características [n_cycles x features] lista para clustering.

    Args:
        center (bool): resta el centroide propio de cada ciclo (compara FORMA,
            ignora la posición absoluta en el espacio PCA). Recomendado True.
        normalize_scale (bool): además de centrar, divide cada ciclo por su propia
            desviación estándar (compara forma pura, ignorando también el tamaño/amplitud
            del ciclo). Útil si crees que familias de distinta amplitud pero misma forma
            se están separando artificialmente por tamaño en vez de por forma.
    """
    X = resampled.copy()
    if center:
        X = X - X.mean(axis=1, keepdims=True)
    if normalize_scale:
        scale = X.std(axis=(1, 2), keepdims=True)
        scale[scale == 0] = 1.0
        X = X / scale
    return X.reshape(X.shape[0], -1)


def build_linkage(resampled, center=True, normalize_scale=False, method="ward"):
    """
    Construye el árbol jerárquico (equivalente a `linkage` en MATLAB) de
    similitud de forma entre ciclos, para poder graficarlo como dendrograma
    y decidir visualmente cuántas familias hay, antes de cortarlo.

    Args:
        resampled (np.ndarray): [n_cycles x n_points x n_dims], salida de resample_cycles.
        center, normalize_scale: ver _flatten_features.
        method (str): método de enlace para scipy.cluster.hierarchy.linkage
            ('ward' es el mismo que usa el script de MATLAB de referencia).

    Returns:
        Z (np.ndarray): matriz de enlace (linkage), para pasar a animate.plot_dendrogram
            y a labels_from_linkage.
        X_flat (np.ndarray): características usadas [n_cycles x features], por si se
            quieren inspeccionar aparte.
    """
    X_flat = _flatten_features(resampled, center=center, normalize_scale=normalize_scale)
    Z = linkage(X_flat, method=method)
    return Z, X_flat


def labels_from_linkage(Z, n_families):
    """Corta el árbol jerárquico en `n_families` grupos (equivalente a `cluster(Z,'maxclust',n)` en MATLAB)."""
    return fcluster(Z, t=n_families, criterion="maxclust") - 1  # a 0-indexado


def renumber_families_by_appearance(cycles, labels):
    """
    Renumera los IDs de familia según el orden en que aparecen por primera vez en
    el tiempo: la familia cuyo primer ciclo/ráfaga ocurre más temprano en la
    grabación pasa a ser la Familia 1, la siguiente en aparecer la Familia 2, etc.
    (en vez del orden arbitrario que les asigna el corte del árbol jerárquico).

    Args:
        cycles (list[dict]): con 't_start' por ciclo (mismo orden que `labels`).
        labels (np.ndarray): [n_cycles], IDs de familia tal como salen de labels_from_linkage.

    Returns:
        np.ndarray: labels renumerados (mismo largo y orden que la entrada), donde
        0 = la familia que aparece primero cronológicamente, 1 = la segunda, etc.
    """
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    first_appearance = {
        lab: min(c["t_start"] for c, l in zip(cycles, labels) if l == lab)
        for lab in unique_labels
    }
    # Ordena los labels originales por su primera aparición cronológica
    order = sorted(unique_labels, key=lambda lab: first_appearance[lab])
    remap = {old_lab: new_lab for new_lab, old_lab in enumerate(order)}

    return np.array([remap[lab] for lab in labels])


def evaluate_clustering(X_flat, labels):
    """
    Métricas de calidad del agrupamiento, para saber qué tan bien separadas
    quedaron las familias que elegiste al cortar el dendrograma:

        - silhouette_score: rango [-1, 1]. MÁS ALTO es mejor. Compara, para cada
          ciclo, qué tan parecido es a los de su propia familia frente a los de
          la familia vecina más cercana. Cerca de 1 = familias muy bien separadas;
          cerca de 0 = familias que se solapan; negativo = probablemente mal
          asignado (más parecido a otra familia que a la suya).

        - davies_bouldin_score: rango [0, ∞). MÁS BAJO es mejor (ojo: al revés
          que silhouette). Mide qué tan compactas son las familias en relación a
          qué tan separadas están entre sí — un valor de 0 sería agrupamiento
          perfecto (imposible en la práctica); valores más chicos = mejor.

    Args:
        X_flat (np.ndarray): [n_cycles x features], las mismas características
            usadas para construir el árbol (salida de build_linkage / _flatten_features).
        labels (np.ndarray): [n_cycles], familia asignada a cada ciclo.

    Returns:
        dict con 'silhouette', 'davies_bouldin', 'n_families'. Si hay menos de 2
        familias (o más familias que muestras), ambas métricas se devuelven como NaN.
    """
    n_families_found = len(np.unique(labels))
    if n_families_found < 2 or n_families_found >= len(labels):
        return dict(silhouette=float("nan"), davies_bouldin=float("nan"), n_families=n_families_found)
    return dict(
        silhouette=float(silhouette_score(X_flat, labels)),
        davies_bouldin=float(davies_bouldin_score(X_flat, labels)),
        n_families=n_families_found,
    )


def mean_trajectory_per_family(resampled, labels, n_families):
    """
    Promedia, punto a punto, los ciclos/ráfagas re-muestreados de cada familia,
    para obtener UNA curva representativa por familia (misma forma que un ciclo
    individual: [n_points x n_dims]).

    Args:
        resampled (np.ndarray): [n_cycles x n_points x n_dims], salida de resample_cycles
            (las mismas coordenadas usadas para el clustering, sin centrar/normalizar).
        labels (np.ndarray): [n_cycles], familia de cada ciclo.
        n_families (int): número de familias.

    Returns:
        np.ndarray [n_families x n_points x n_dims]
    """
    n_points, n_dims = resampled.shape[1], resampled.shape[2]
    means = np.full((n_families, n_points, n_dims), np.nan)
    for fam in range(n_families):
        members = resampled[labels == fam]
        if len(members) > 0:
            means[fam] = members.mean(axis=0)
    return means


def cluster_cycles(resampled, n_families=None, center=True, k_range=(2, 8), random_state=0):
    """
    [Alternativa] Agrupa los ciclos re-muestreados en familias por forma usando K-Means
    con selección automática de k (silhouette score). Se mantiene disponible por si se
    prefiere sobre el flujo jerárquico (build_linkage + labels_from_linkage), pero el
    flujo recomendado por defecto es el jerárquico, ya que permite inspeccionar el
    dendrograma antes de decidir cuántas familias cortar, en vez de confiar ciegamente
    en la selección automática (que tiende a ser conservadora y subestimar el número
    real de familias visualmente distinguibles).

    Returns:
        labels (np.ndarray): [n_cycles], id de familia (0..n_families-1) de cada ciclo.
        n_families (int): número de familias usado.
        model (KMeans): modelo ajustado (útil para inspeccionar centroides, etc).
    """
    n_cycles = resampled.shape[0]
    X_flat = _flatten_features(resampled, center=center, normalize_scale=False)

    if n_families is None:
        k_min, k_max = k_range
        k_max = min(k_max, n_cycles - 1)
        if k_max < k_min:
            n_families = 1
        else:
            best_k, best_score = k_min, -np.inf
            for k in range(k_min, k_max + 1):
                km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X_flat)
                if len(np.unique(km.labels_)) < 2:
                    continue
                score = silhouette_score(X_flat, km.labels_)
                if score > best_score:
                    best_score, best_k = score, k
            n_families = best_k

    if n_families <= 1:
        return np.zeros(n_cycles, dtype=int), 1, None

    model = KMeans(n_clusters=n_families, n_init=10, random_state=random_state).fit(X_flat)
    return model.labels_, n_families, model
