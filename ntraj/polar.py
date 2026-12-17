"""
Gráficas polares y clasificación de neuronas según su fase, siguiendo la descripción de
Bush & Ramirez (Nat Neurosci 2024, Fig. 1e-h):

  * Fase por EVENTOS (no de Hilbert): cada ráfaga/respiración empieza en fase 0 y termina en
    fase pi (interpolación lineal en el tiempo), y el intervalo hasta el siguiente inicio recorre
    de -pi a 0. Así, "durante la ráfaga" = 0..pi y "entre ráfagas" = -pi..0.
  * Curva de sintonía de cada neurona = P(fase | spike) / P(fase): spikes por bin de fase divididos
    entre el tiempo que se pasa en esa fase (100 bins), suavizada con un filtro Savitzky-Golay de
    3 muestras y normalizada a su máximo.
  * Selectividad direccional L = |sum r(fi) exp(i fi)| / sum r(fi)   (1 - varianza circular).
  * Fase preferida y clasificación: fásicas (inspiratorias 0..pi, espiratorias -pi..0) y tónicas.
  * HISTOGRAMA ANGULAR de fase preferida (Fig. 1g): ángulo = fase, radio = NÚMERO DE NEURONAS cuya
    fase preferida cae en ese bin. Se puede calcular con todos los ciclos o solo con los ciclos de
    cada familia de curvas (cada neurona recalcula su fase preferida con los spikes de esa familia).

Diferencia importante con el artículo: Bush clasifica "fásica/tónica" con el límite inferior de la
coherencia multitaper de Chronux (Clb > 0.1, IC 99.9 %). Aquí no se calcula Chronux; se usa como
sustituto un criterio sobre la propia sintonía: prueba de Rayleigh significativa (p < alpha) Y
selectividad L >= min_L. Ambos umbrales son ajustables.
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

CLASS_COLORS = {"insp": "#d62728", "exp": "#1f77b4", "tonic": "#7f7f7f"}


# ---------------------------------------------------------------------------
# Fase por eventos
# ---------------------------------------------------------------------------
def burst_events(bursts):
    """(inicios, finales) en segundos, ordenados, a partir de clustering.detect_bursts."""
    on = np.array([b["t_start"] for b in bursts], dtype=float)
    off = np.array([b["t_end"] for b in bursts], dtype=float)
    order = np.argsort(on)
    return on[order], off[order]


def _valid_cycles(onsets, offsets):
    """Ciclo k (inicio k -> inicio k+1) válido si inicio_k < fin_k < inicio_{k+1}."""
    return (offsets[:-1] > onsets[:-1]) & (offsets[:-1] < onsets[1:])


def event_phase(times, onsets, offsets):
    """
    Fase (-pi, pi] de cada tiempo, según la definición por eventos del artículo.
    NaN antes del primer inicio, después del último inicio, o en ciclos inválidos.
    """
    times = np.asarray(times, dtype=float)
    phase = np.full(times.shape, np.nan)
    if len(onsets) < 2:
        return phase
    valid = _valid_cycles(onsets, offsets)
    k = np.searchsorted(onsets, times, side="right") - 1
    ok = (k >= 0) & (k < len(onsets) - 1)
    ok[ok] = valid[k[ok]]
    kk, t = k[ok], times[ok]
    on, off, nxt = onsets[kk], offsets[kk], onsets[kk + 1]
    phase[ok] = np.where(t <= off, np.pi * (t - on) / (off - on),
                         -np.pi + np.pi * (t - off) / (nxt - off))
    return phase


def event_phase_occupancy(onsets, offsets, n_bins, cycle_mask=None):
    """
    Tiempo (s) que la fase por eventos pasa en cada bin. Como la fase es lineal en el tiempo dentro de
    cada tramo, cada ciclo reparte su duración de inspiración (0..pi) y de espiración (-pi..0) de
    forma uniforme entre los bins correspondientes: el cálculo es exacto, sin rejilla temporal.
    """
    valid = _valid_cycles(onsets, offsets)
    if cycle_mask is not None:                       # solo los ciclos elegidos (p.ej. los de una familia)
        valid = valid & np.asarray(cycle_mask, dtype=bool)[:-1]
    d_insp = (offsets[:-1] - onsets[:-1])[valid].sum()
    d_exp = (onsets[1:] - offsets[:-1])[valid].sum()
    half = n_bins // 2
    occ = np.empty(n_bins)
    occ[:half] = d_exp / half     # bins de -pi a 0
    occ[half:] = d_insp / half    # bins de 0 a pi
    return occ


def label_event_cycles(onsets, offsets, seg_starts, seg_ends, seg_labels):
    """
    Familia de cada ciclo por eventos (inicio k -> inicio k+1): la del segmento de familia que contiene el
    punto medio de su ráfaga. -1 si ese punto no cae en ningún segmento clasificado.
    """
    out = np.full(len(onsets), -1, dtype=int)
    seg_starts, seg_ends, seg_labels = map(np.asarray, (seg_starts, seg_ends, seg_labels))
    if len(seg_starts) == 0:
        return out
    order = np.argsort(seg_starts)
    s, e, lab = seg_starts[order], seg_ends[order], seg_labels[order]
    mid = (np.asarray(onsets) + np.asarray(offsets)) / 2
    i = np.searchsorted(s, mid, side="right") - 1
    ok = i >= 0
    ok[ok] = mid[ok] <= e[i[ok]]
    out[ok] = lab[i[ok]]
    return out


def spike_cycle_labels(spike_times, onsets, cycle_labels):
    """Familia (de su ciclo por eventos) de cada spike; -1 fuera de los ciclos completos."""
    k = np.searchsorted(onsets, spike_times, side="right") - 1
    ok = (k >= 0) & (k < len(onsets) - 1)
    out = np.full(len(spike_times), -1, dtype=int)
    out[ok] = np.asarray(cycle_labels)[k[ok]]
    return out


def phase_occupancy_from_samples(phase, dt, n_bins):
    """Tiempo (s) por bin para una fase muestreada uniformemente (p.ej. la de Hilbert)."""
    ph = phase[np.isfinite(phase)]
    counts, _ = np.histogram(ph, bins=np.linspace(-np.pi, np.pi, n_bins + 1))
    return counts * dt


# ---------------------------------------------------------------------------
# Sintonía por neurona
# ---------------------------------------------------------------------------
def phase_tuning_counts(spike_phase, rows, n_neurons, n_bins):
    """Spikes por (neurona, bin de fase)."""
    ok = np.isfinite(spike_phase)
    b = np.minimum(((spike_phase[ok] + np.pi) / (2 * np.pi) * n_bins).astype(np.int64), n_bins - 1)
    flat = rows[ok].astype(np.int64) * n_bins + b
    return np.bincount(flat, minlength=n_neurons * n_bins).reshape(n_neurons, n_bins).astype(float)


def normalize_tuning(rate):
    """Suavizado Savitzky-Golay de 3 muestras (circular) y normalización al máximo de cada neurona."""
    sm = savgol_filter(rate, 3, 1, axis=1, mode="wrap")
    mx = sm.max(axis=1, keepdims=True)
    mx[mx <= 0] = 1.0
    return sm / mx, sm


def directional_selectivity(rate, centers):
    """L = |sum r exp(i fi)| / sum r  y la fase del vector medio."""
    z = (rate * np.exp(1j * centers)).sum(axis=1)
    tot = rate.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.where(tot > 0, np.abs(z) / tot, 0.0)
    return L, np.angle(z)


def analyze_phase_tuning(spike_times, spike_clusters, neuron_ids, method, onsets=None, offsets=None,
                         phase_t=None, phase=None, n_bins=100, alpha=1e-3, min_L=0.1, cycle_mask=None, pref="peak"):
    """
    Calcula sintonía, selectividad, fase preferida y clasificación de cada neurona.

    Args:
        spike_times (np.ndarray): tiempos (s) de todos los spikes.
        spike_clusters (np.ndarray): índice (compacto) de neurona de cada spike.
        neuron_ids (np.ndarray | None): id de cada índice compacto (p.ej. id original de Kilosort).
        method (str): 'event' (fase por eventos; usa onsets/offsets) o 'hilbert' (usa phase_t/phase).
        n_bins (int): bins de fase (par; 100 como en el artículo).
        alpha, min_L: criterio de "fásica" (Rayleigh p < alpha y L >= min_L).
        cycle_mask (np.ndarray bool | None): [len(onsets)], usa solo estos ciclos para la ocupación de fase
            (con `method='event'`); los spikes deben venir ya restringidos a esos ciclos.
        pref (str): 'peak' (fase del máximo de la curva de sintonía) o 'vector' (fase del vector medio,
            más estable cuando hay pocos spikes) como "fase preferida".

    Returns:
        dict con 'table' (DataFrame por neurona), 'tuning_norm' [neuronas x bins], 'tuning_rate'
        (spikes/s), 'centers' (centros de bin) y 'occupancy' (s por bin).
    """
    import pandas as pd
    from .phase_coherence import circular_stats

    n_bins = int(n_bins) + (int(n_bins) % 2)
    centers = -np.pi + (np.arange(n_bins) + 0.5) * (2 * np.pi / n_bins)

    uniq = np.unique(spike_clusters)
    rows = np.searchsorted(uniq, spike_clusters)

    if method == "event":
        sp_phase = event_phase(spike_times, onsets, offsets)
        occ = event_phase_occupancy(onsets, offsets, n_bins, cycle_mask)
    else:
        c, s = np.interp(spike_times, phase_t, np.cos(phase)), np.interp(spike_times, phase_t, np.sin(phase))
        sp_phase = np.arctan2(s, c)
        occ = phase_occupancy_from_samples(phase, float(np.median(np.diff(phase_t))), n_bins)

    counts = phase_tuning_counts(sp_phase, rows, len(uniq), n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(occ > 0, counts / occ, 0.0)
    tuning_norm, tuning_sm = normalize_tuning(rate)
    L, vec_phase = directional_selectivity(tuning_sm, centers)
    peak_phase = centers[np.argmax(tuning_sm, axis=1)]

    # Estadística de los spikes de cada neurona (Rayleigh) con la misma fase
    order = np.argsort(rows, kind="stable")
    rs, ps = rows[order], sp_phase[order]
    lo = np.searchsorted(rs, np.arange(len(uniq)), "left")
    hi = np.searchsorted(rs, np.arange(len(uniq)), "right")
    R_sp, p_ray, n_used = np.zeros(len(uniq)), np.ones(len(uniq)), np.zeros(len(uniq), dtype=int)
    for i, (a, b) in enumerate(zip(lo, hi)):
        ph = ps[a:b]
        ph = ph[np.isfinite(ph)]
        if len(ph) >= 2:
            st = circular_stats(ph)
            R_sp[i], p_ray[i], n_used[i] = st["R"], st["rayleigh_p"], st["n"]

    pref_phase = vec_phase if pref == "vector" else peak_phase
    phasic = (p_ray < alpha) & (L >= min_L)
    cls = np.where(~phasic, "tonic", np.where(pref_phase >= 0, "insp", "exp"))

    ids = uniq if neuron_ids is None else np.asarray(neuron_ids)[uniq]
    table = pd.DataFrame(dict(
        cluster_id=ids, n_spikes_in_cycles=n_used, preferred_phase=pref_phase, preferred_phase_peak=peak_phase,
        preferred_phase_vector=vec_phase, selectivity_L=L, vector_strength_R=R_sp,
        rayleigh_p=p_ray, phasic=phasic, **{"class": cls}))
    return dict(table=table, tuning_norm=tuning_norm, tuning_rate=rate, centers=centers, occupancy=occ)


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------
def _radian_ticks(ax):
    """Marcas angulares en radianes (la fase del artículo), no en grados."""
    ax.set_xticks(np.arange(8) * np.pi / 4)
    ax.set_xticklabels(["0", "π/4", "π/2", "3π/4", "±π", "-3π/4", "-π/2", "-π/4"], fontsize=8)


def _names(labels):
    return {"insp": labels[0], "exp": labels[1], "tonic": labels[2]}


def plot_tuning_examples(res, fn_out, labels=("inspiratoria", "espiratoria", "tónica"), n_per_class=3, dpi=150):
    """Curvas de sintonía polares (Fig. 1e): radio = tasa máx-normalizada, ángulo = fase."""
    tab, tun, cen = res["table"], res["tuning_norm"], res["centers"]
    names = _names(labels)
    with plt.style.context("default"):
        fig, axes = plt.subplots(3, n_per_class, figsize=(3.1 * n_per_class, 9.3),
                                 subplot_kw=dict(projection="polar"), squeeze=False)
        for r, c in enumerate(["insp", "exp", "tonic"]):
            sub = tab[tab["class"] == c]
            # fásicas: las más selectivas; tónicas: las de más spikes
            sub = sub.sort_values("n_spikes_in_cycles" if c == "tonic" else "selectivity_L", ascending=False)
            for j in range(n_per_class):
                ax = axes[r, j]
                if j >= len(sub):
                    ax.axis("off")
                    continue
                row = sub.iloc[j]
                idx = int(sub.index[j])          # el índice de la tabla es la fila de `tun`
                th, rr = np.r_[cen, cen[0]], np.r_[tun[idx], tun[idx][0]]
                ax.plot(th, rr, color=CLASS_COLORS[c], lw=2)
                ax.fill(th, rr, color=CLASS_COLORS[c], alpha=0.2)
                ax.set_ylim(0, 1)
                ax.set_yticks([0.5, 1.0])
                ax.set_yticklabels([])
                _radian_ticks(ax)
                ax.set_title(f"{names[c]}\nid {row['cluster_id']}  L={row['selectivity_L']:.2f}", fontsize=9)
        fig.suptitle("Curvas de sintonía por fase (radio = tasa normalizada; mitad superior = 0 a π)", fontsize=11)
        fig.tight_layout()
        fig.savefig(fn_out, dpi=dpi)
        plt.close(fig)


def angular_histogram_counts(phases, n_bins):
    """Nº de neuronas por bin angular. Devuelve (conteos, centros de bin)."""
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    counts, _ = np.histogram(np.asarray(phases, dtype=float), bins=edges)
    return counts, (edges[:-1] + edges[1:]) / 2


def _draw_angular_hist(ax, phases, n_bins, rmax=None, title=""):
    """Histograma angular: theta = fase, r = número de neuronas (rojo 0..pi, azul -pi..0)."""
    from matplotlib.ticker import MaxNLocator
    counts, mids = angular_histogram_counts(phases, n_bins)
    ax.bar(mids, counts, width=2 * np.pi / n_bins * 0.96,
           color=[CLASS_COLORS["insp"] if m >= 0 else CLASS_COLORS["exp"] for m in mids],
           alpha=0.9, edgecolor="white", linewidth=0.6)
    _radian_ticks(ax)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.set_ylim(0, rmax if rmax else max(1, counts.max()) * 1.08)
    ax.set_title(title, fontsize=10, pad=14)
    return counts


def plot_angular_histogram(phases, fn_out, n_bins=24, title="Fase preferida (histograma angular)", note="", dpi=150):
    """Un solo histograma angular (p.ej. todas las neuronas fásicas con todos los ciclos)."""
    with plt.style.context("default"):
        fig = plt.figure(figsize=(6.2, 6.2))
        ax = fig.add_subplot(111, projection="polar")
        _draw_angular_hist(ax, phases, n_bins, title=title + "\nradio = nº de neuronas" + (f"\n{note}" if note else ""))
        fig.savefig(fn_out, dpi=dpi, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)


def plot_angular_histograms_grid(groups, fn_out, n_bins=24, note="", dpi=150, max_cols=3):
    """
    Una cuadrícula de histogramas angulares, uno por grupo (p.ej. Todas + cada familia), con el MISMO
    radio máximo en todos para poder compararlos directamente.

    Args:
        groups (list[tuple]): (nombre, fases_preferidas_de_las_neuronas_fásicas, subtítulo).
    """
    all_counts = [angular_histogram_counts(ph, n_bins)[0].max() if len(ph) else 0 for _, ph, _ in groups]
    rmax = max(1, max(all_counts)) * 1.08
    n = len(groups)
    ncols = min(max_cols, n)
    nrows = int(np.ceil(n / ncols))
    fig_h = 5.3 * nrows + 1.1
    with plt.style.context("default"):
        fig = plt.figure(figsize=(5.4 * ncols, fig_h))
        gs = fig.add_gridspec(nrows, ncols, top=1 - 1.1 / fig_h, bottom=0.03, hspace=0.22, wspace=0.28)
        for g, (name, ph, sub) in enumerate(groups):
            ax = fig.add_subplot(gs[g // ncols, g % ncols], projection="polar")
            _draw_angular_hist(ax, ph, n_bins, rmax=rmax, title=f"{name}\n{sub}")
            ax.tick_params(axis="y", labelsize=8)
        fig.suptitle("Histogramas angulares de fase preferida (radio = nº de neuronas fásicas; mismo radio en todos)"
                     + (f"\n{note}" if note else ""), fontsize=11, y=1 - 0.1 / fig_h, va="top")
        fig.savefig(fn_out, dpi=dpi, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)


def plot_phase_tiling(res, fn_out, dpi=150):
    """Neuronas fásicas ordenadas por fase preferida: tejen todo el ciclo (Fig. 1f). Devuelve False si no hay fásicas."""
    tab, tun, cen = res["table"], res["tuning_norm"], res["centers"]
    sel = np.where(tab["phasic"].values)[0]
    if len(sel) == 0:
        return False
    order = sel[np.argsort(tab["preferred_phase"].values[sel])]
    M = tun[order]
    M2 = np.tile(M, (2, 2))                                     # duplicado en ambos ejes, para ver los límites del ciclo
    active = (M >= 0.1).mean(axis=0) * 100
    with plt.style.context("default"):
        fig = plt.figure(figsize=(9.5, 8))
        gs = fig.add_gridspec(2, 2, width_ratios=[40, 1], height_ratios=[4, 1], wspace=0.03, hspace=0.08)
        a1 = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[0, 1])
        a2 = fig.add_subplot(gs[1, 0], sharex=a1)
        im = a1.imshow(M2, aspect="auto", cmap="viridis", vmin=0, vmax=1, origin="lower",
                       extent=[-np.pi, 3 * np.pi, 0, M2.shape[0]])
        a1.axvline(0, color="w", lw=0.8, ls="--")
        a1.axvline(np.pi, color="w", lw=0.8, ls="--")
        a1.set_ylabel("Neuronas fásicas (ordenadas por fase preferida)")
        a1.set_title(f"Teselación del ciclo por {len(order)} neuronas fásicas (se repite dos veces para ver los bordes)", fontsize=10)
        plt.setp(a1.get_xticklabels(), visible=False)
        fig.colorbar(im, cax=cax, label="Tasa normalizada")
        a2.plot(np.r_[cen, cen + 2 * np.pi], np.r_[active, active], color="k")
        a2.axvline(0, color="0.5", lw=0.8, ls="--")
        a2.axvline(np.pi, color="0.5", lw=0.8, ls="--")
        a2.set_ylim(0, 105)
        a2.set_ylabel("% activas\n(>10 % del máx.)")
        a2.set_xlabel("Fase (rad)")
        a2.set_xlim(-np.pi, 3 * np.pi)
        a2.set_xticks(np.arange(-1, 4) * np.pi)
        a2.set_xticklabels(["-π", "0", "π", "2π", "3π"])
        fig.savefig(fn_out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return True
