"""
Estadística de las familias de curvas alrededor de cada evento.

Para cada evento se compara el periodo ANTES [t_evento - win_before, t_evento) con el periodo
DESPUÉS [t_evento, t_evento + win_after) (recortados al registro). Cada ciclo/ráfaga clasificado
se asigna a un periodo según el punto medio de su intervalo.

Qué se calcula, por evento y periodo:
  * Aparición: nº de ciclos de cada familia, su proporción y su tasa (ciclos por minuto).
  * Cambios y recurrencia: se recorre la secuencia de familias de los ciclos consecutivos.
    - cambio      = el ciclo siguiente es de OTRA familia;
    - recurrencia = el ciclo siguiente es de la MISMA familia.
    (cambios + recurrencias = nº de transiciones, así que sus fracciones suman 1.)
    También: recurrencia esperada por azar (suma de proporciones al cuadrado: lo que pasaría si
    las familias salieran al azar con esas mismas proporciones), longitud media de racha
    (ciclos seguidos de la misma familia) y probabilidad de recurrencia de cada familia
    P(siguiente = f | actual = f).
  * Matrices de transición (de qué familia a cuál).
  * "Cambio en el evento": si la última familia antes del evento difiere de la primera después.
  * Perfil peri-evento: tasa de cada familia en bins de tiempo relativos al evento.
Y un resumen entre eventos (media, error estándar, diferencia después - antes y prueba de
Wilcoxon pareada por evento).

Los ciclos descartados (p.ej. por longitud de arco mínima) no forman parte de la secuencia: las
transiciones se cuentan entre ciclos CLASIFICADOS consecutivos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PERIODS = ("antes", "despues")


# ---------------------------------------------------------------------------
# Bloques elementales
# ---------------------------------------------------------------------------
def family_sequence(seg_mid, labels, t0, t1):
    """Familias (0-indexadas) de los ciclos cuyo punto medio cae en [t0, t1), en orden temporal."""
    m = (seg_mid >= t0) & (seg_mid < t1)
    return np.asarray(labels)[m]


def transition_counts(seq, n_fam):
    """Matriz [origen x destino] con las transiciones entre ciclos consecutivos."""
    M = np.zeros((n_fam, n_fam), dtype=int)
    if len(seq) > 1:
        np.add.at(M, (seq[:-1], seq[1:]), 1)
    return M


def run_lengths(seq):
    """Longitudes de las rachas de la misma familia."""
    if len(seq) == 0:
        return np.array([], dtype=int)
    cuts = np.flatnonzero(np.diff(seq) != 0)
    edges = np.r_[0, cuts + 1, len(seq)]
    return np.diff(edges)


def period_metrics(seq, n_fam, duration_s):
    """Todas las métricas de un periodo (secuencia de familias + duración en s)."""
    seq = np.asarray(seq, dtype=int)
    n = len(seq)
    nan = np.full(n_fam, np.nan)
    counts = np.bincount(seq, minlength=n_fam) if n else np.zeros(n_fam, dtype=int)
    prop = counts / n if n else nan
    rate = counts / duration_s * 60.0 if duration_s > 0 else nan
    M = transition_counts(seq, n_fam)
    n_tr, n_same = int(M.sum()), int(np.trace(M))
    out_n = M.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec_fam = np.where(out_n > 0, np.diag(M) / np.maximum(out_n, 1), np.nan)
    rl = run_lengths(seq)
    return dict(
        n=n, counts=counts, prop=prop, rate=rate, M=M, n_trans=n_tr, n_same=n_same, n_change=n_tr - n_same,
        frac_change=(n_tr - n_same) / n_tr if n_tr else np.nan, frac_same=n_same / n_tr if n_tr else np.nan,
        expected_same=float(np.sum(prop ** 2)) if n else np.nan, mean_run=float(rl.mean()) if len(rl) else np.nan,
        n_distinct=int((counts > 0).sum()), rec_fam=rec_fam, out_n=out_n,
        rate_total=n / duration_s * 60.0 if duration_s > 0 else np.nan, duration=duration_s)


def _wilcoxon(a, b):
    """p de Wilcoxon pareada (NaN si hay menos de 5 pares válidos o todas las diferencias son 0)."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan
    try:
        return float(wilcoxon(a[ok], b[ok]).pvalue)
    except ValueError:
        return np.nan


def _mean_sem(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


# ---------------------------------------------------------------------------
# Cálculo principal
# ---------------------------------------------------------------------------
def compute_event_statistics(seg_mid, labels, n_families, windows, bin_s=10.0):
    """
    Args:
        seg_mid (np.ndarray): punto medio (s) de cada ciclo/ráfaga CLASIFICADO.
        labels (np.ndarray): familia (0-indexada) de cada ciclo.
        n_families (int): número de familias.
        windows (list[dict]): por evento: idx, t_event, t0, tf (segundos; ya recortadas al registro).
        bin_s (float): ancho (s) de los bins del perfil peri-evento.

    Returns:
        dict de DataFrames: eventos, apariciones, cambios_recurrencia, transiciones,
        recurrencia_por_familia, perieventos, resumen, notas; y 'raw' con las métricas por evento.
    """
    seg_mid = np.asarray(seg_mid, float)
    labels = np.asarray(labels, int)
    order = np.argsort(seg_mid)
    seg_mid, labels = seg_mid[order], labels[order]
    n = int(n_families)
    fam_name = [f"Familia {k + 1}" for k in range(n)]

    ev_rows, app_rows, chg_rows, tr_rows, rec_rows = [], [], [], [], []
    per_event = {}
    pooled = {p: np.zeros((n, n), dtype=int) for p in PERIODS}

    for w in windows:
        te = w["t_event"]
        bounds = {"antes": (w["t0"], te), "despues": (te, w["tf"])}
        seqs = {}
        for per, (a, b) in bounds.items():
            seq = family_sequence(seg_mid, labels, a, b)
            seqs[per] = seq
            m = period_metrics(seq, n, b - a)
            per_event[(w["idx"], per)] = m
            pooled[per] += m["M"]
            for k in range(n):
                app_rows.append(dict(evento=w["idx"], periodo=per, familia=k + 1, n_ciclos=int(m["counts"][k]),
                                     proporcion=m["prop"][k], tasa_por_min=m["rate"][k], n_ciclos_periodo=m["n"]))
            chg_rows.append(dict(
                evento=w["idx"], periodo=per, duracion_s=b - a, n_ciclos=m["n"], tasa_ciclos_por_min=m["rate_total"],
                n_transiciones=m["n_trans"], n_cambios=m["n_change"], n_recurrencias=m["n_same"],
                frac_cambios=m["frac_change"], frac_recurrencias=m["frac_same"],
                recurrencia_esperada_azar=m["expected_same"], recurrencia_menos_azar=m["frac_same"] - m["expected_same"],
                racha_media=m["mean_run"], n_familias_distintas=m["n_distinct"]))
            for i in range(n):
                for j in range(n):
                    tr_rows.append(dict(evento=w["idx"], periodo=per, familia_origen=i + 1, familia_destino=j + 1,
                                        n=int(m["M"][i, j]),
                                        prob=m["M"][i, j] / m["out_n"][i] if m["out_n"][i] else np.nan))
                rec_rows.append(dict(evento=w["idx"], periodo=per, familia=i + 1, n_salidas=int(m["out_n"][i]),
                                     n_recurrencias=int(m["M"][i, i]), prob_recurrencia=m["rec_fam"][i]))
        last_b = int(seqs["antes"][-1]) + 1 if len(seqs["antes"]) else np.nan
        first_a = int(seqs["despues"][0]) + 1 if len(seqs["despues"]) else np.nan
        both = len(seqs["antes"]) > 0 and len(seqs["despues"]) > 0
        ev_rows.append(dict(
            evento=w["idx"], t_evento_s=te, inicio_antes_s=w["t0"], fin_despues_s=w["tf"],
            dur_antes_s=te - w["t0"], dur_despues_s=w["tf"] - te, familia_ultimo_ciclo_antes=last_b,
            familia_primer_ciclo_despues=first_a,
            cambio_en_el_evento=("si" if last_b != first_a else "no") if both else "sin_dato"))

    # transiciones agrupadas (todos los eventos)
    for per in PERIODS:
        M = pooled[per]
        out_n = M.sum(axis=1)
        for i in range(n):
            for j in range(n):
                tr_rows.append(dict(evento="todos", periodo=per, familia_origen=i + 1, familia_destino=j + 1,
                                    n=int(M[i, j]), prob=M[i, j] / out_n[i] if out_n[i] else np.nan))
            rec_rows.append(dict(evento="todos", periodo=per, familia=i + 1, n_salidas=int(out_n[i]),
                                 n_recurrencias=int(M[i, i]), prob_recurrencia=M[i, i] / out_n[i] if out_n[i] else np.nan))

    # ---- perfil peri-evento ----
    max_b = max(w["t_event"] - w["t0"] for w in windows)
    max_a = max(w["tf"] - w["t_event"] for w in windows)
    edges = np.arange(-np.ceil(max_b / bin_s) * bin_s, np.ceil(max_a / bin_s) * bin_s + 1e-9, bin_s)
    nb = len(edges) - 1
    rates = np.full((len(windows), n, nb), np.nan)
    for e, w in enumerate(windows):
        lo, hi = -(w["t_event"] - w["t0"]), (w["tf"] - w["t_event"])
        valid = (edges[:-1] >= lo - 1e-9) & (edges[1:] <= hi + 1e-9)
        rel = seg_mid - w["t_event"]
        for k in range(n):
            c, _ = np.histogram(rel[labels == k], bins=edges)
            rates[e, k, valid] = c[valid] / bin_s * 60.0
    peri_rows = []
    for k in range(n):
        for b in range(nb):
            col = rates[:, k, b]
            mu, se = _mean_sem(col)
            peri_rows.append(dict(bin_inicio_s=edges[b], bin_fin_s=edges[b + 1], bin_centro_s=(edges[b] + edges[b + 1]) / 2,
                                  familia=k + 1, tasa_media_por_min=mu, sem=se, n_eventos=int(np.isfinite(col).sum())))

    # ---- resumen entre eventos ----
    ids = [w["idx"] for w in windows]
    summary = []

    def add(metric, family, before, after):
        mb, sb = _mean_sem(before)
        ma, sa = _mean_sem(after)
        summary.append(dict(metrica=metric, familia=family, media_antes=mb, sem_antes=sb, media_despues=ma,
                            sem_despues=sa, diferencia_despues_menos_antes=ma - mb if np.isfinite(mb) and np.isfinite(ma) else np.nan,
                            n_eventos=int((np.isfinite(before) & np.isfinite(after)).sum()),
                            p_wilcoxon=_wilcoxon(before, after)))

    def arr(per, f):
        return np.array([f(per_event[(i, per)]) for i in ids], float)

    for name, f in [("tasa_ciclos_por_min", lambda m: m["rate_total"]), ("frac_cambios", lambda m: m["frac_change"]),
                    ("frac_recurrencias", lambda m: m["frac_same"]),
                    ("recurrencia_menos_azar", lambda m: m["frac_same"] - m["expected_same"]),
                    ("racha_media", lambda m: m["mean_run"]), ("n_familias_distintas", lambda m: m["n_distinct"])]:
        add(name, "todas", arr("antes", f), arr("despues", f))
    for k in range(n):
        add("proporcion", k + 1, arr("antes", lambda m, k=k: m["prop"][k]), arr("despues", lambda m, k=k: m["prop"][k]))
        add("tasa_por_min", k + 1, arr("antes", lambda m, k=k: m["rate"][k]), arr("despues", lambda m, k=k: m["rate"][k]))
        add("prob_recurrencia", k + 1, arr("antes", lambda m, k=k: m["rec_fam"][k]),
            arr("despues", lambda m, k=k: m["rec_fam"][k]))
    ev_df = pd.DataFrame(ev_rows)
    n_chg = int((ev_df["cambio_en_el_evento"] == "si").sum())
    n_ok = int((ev_df["cambio_en_el_evento"] != "sin_dato").sum())
    summary.append(dict(metrica="frac_eventos_con_cambio_de_familia_en_el_evento", familia="todas",
                        media_antes=np.nan, sem_antes=np.nan, media_despues=n_chg / n_ok if n_ok else np.nan,
                        sem_despues=np.nan, diferencia_despues_menos_antes=np.nan, n_eventos=n_ok, p_wilcoxon=np.nan))

    ordered = sorted(windows, key=lambda w: w["t_event"])
    overlap = any(b["t0"] < a["tf"] for a, b in zip(ordered[:-1], ordered[1:]))
    notes = pd.DataFrame({"nota": [
        "Antes = [t_evento - win_before, t_evento); Despues = [t_evento, t_evento + win_after). Recortados al registro; las tasas usan la duración real de cada periodo.",
        "Cada ciclo/ráfaga clasificado cuenta en el periodo donde cae el punto medio de su intervalo. Los ciclos descartados (p.ej. longitud de arco mínima) no están en la secuencia.",
        "Cambio = el ciclo siguiente es de otra familia; recurrencia = de la misma familia. Se cuentan entre ciclos clasificados consecutivos dentro de cada periodo (la transición que cruza el evento NO se cuenta; se reporta aparte como cambio_en_el_evento).",
        "recurrencia_esperada_azar = suma de proporciones^2 del periodo: la recurrencia que habría si las familias salieran al azar con esas proporciones. recurrencia_menos_azar > 0 indica más repetición de la esperada.",
        "p_wilcoxon: prueba de rangos con signo pareada por evento (antes vs después), solo con 5 o más eventos válidos. Sin corrección por comparaciones múltiples.",
        ("ATENCIÓN: hay ventanas de eventos que se traslapan; un mismo ciclo puede contar en varios eventos y los eventos no son independientes (las p serán optimistas)."
         if overlap else "Las ventanas de los eventos no se traslapan."),
    ]})
    return dict(
        eventos=ev_df, apariciones=pd.DataFrame(app_rows), cambios_recurrencia=pd.DataFrame(chg_rows),
        transiciones=pd.DataFrame(tr_rows), recurrencia_por_familia=pd.DataFrame(rec_rows),
        perieventos=pd.DataFrame(peri_rows), resumen=pd.DataFrame(summary), notas=notes,
        raw=dict(per_event=per_event, pooled=pooled, ids=ids, edges=edges, rates=rates, n_families=n, overlap=overlap))


# ---------------------------------------------------------------------------
# Salidas: CSV + Excel
# ---------------------------------------------------------------------------
def write_tables(stats, outdir, xlsx_name="estadistica_eventos.xlsx"):
    """Guarda cada tabla como CSV (carpeta estadistica_eventos/) y todas juntas en un Excel. Devuelve (ruta_excel|None)."""
    from pathlib import Path
    outdir = Path(outdir)
    sub = outdir / "estadistica_eventos"
    sub.mkdir(parents=True, exist_ok=True)
    names = ["resumen", "eventos", "apariciones", "cambios_recurrencia", "transiciones", "recurrencia_por_familia",
             "perieventos", "notas"]
    for nm in names:
        stats[nm].to_csv(sub / f"{nm}.csv", index=False, encoding="utf-8-sig")   # utf-8-sig: Excel abre bien los acentos
    try:
        with pd.ExcelWriter(outdir / xlsx_name, engine="openpyxl") as xw:
            for nm in names:
                df = stats[nm]
                df.to_excel(xw, sheet_name=nm[:31], index=False)
                ws = xw.sheets[nm[:31]]
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 90)
                ws.freeze_panes = "A2"
        return outdir / xlsx_name
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------
def _colors(n):
    return [plt.get_cmap("tab10")(k % 10) for k in range(n)]


def _p_text(p):
    return "" if not np.isfinite(p) else (f"p={p:.3f}" if p >= 0.001 else "p<0.001")


def plot_family_appearance(stats, fn_out, dpi=150):
    """Perfil peri-evento de cada familia (tasa) y proporción de cada familia antes vs después."""
    raw, n = stats["raw"], stats["raw"]["n_families"]
    cols = _colors(n)
    peri, summ = stats["perieventos"], stats["resumen"]
    with plt.style.context("default"):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
        for k in range(n):
            d = peri[peri["familia"] == k + 1]
            x, y, s = d["bin_centro_s"].values, d["tasa_media_por_min"].values, d["sem"].fillna(0).values
            a1.plot(x, y, color=cols[k], lw=2, label=f"Familia {k + 1}")
            a1.fill_between(x, y - s, y + s, color=cols[k], alpha=0.15)
        a1.axvline(0, color="k", ls="--", lw=1.2)
        a1.set_xlabel("Tiempo respecto al evento (s)")
        a1.set_ylabel("Ciclos por minuto (media entre eventos ± EE)")
        a1.set_title(f"Aparición de cada familia alrededor del evento (n={len(raw['ids'])} eventos)")
        a1.legend(fontsize=8, ncol=min(n, 4))

        ids = raw["ids"]
        w = 0.38
        for k in range(n):
            for s, (per, off, hatch) in enumerate([("antes", -w / 2, ""), ("despues", w / 2, "//")]):
                v = np.array([raw["per_event"][(i, per)]["prop"][k] for i in ids], float) * 100
                mu, se = _mean_sem(v)
                a2.bar(k + off, mu, w, color=cols[k], hatch=hatch, edgecolor="k", alpha=0.85 if s == 0 else 0.55,
                       yerr=se if np.isfinite(se) else None, capsize=3)
                a2.scatter(np.full(np.isfinite(v).sum(), k + off) + np.random.default_rng(k).uniform(-0.06, 0.06, np.isfinite(v).sum()),
                           v[np.isfinite(v)], s=9, color="k", alpha=0.45, zorder=3)
            row = summ[(summ["metrica"] == "proporcion") & (summ["familia"] == k + 1)]
            if len(row):
                a2.text(k, a2.get_ylim()[1] * 0.98, _p_text(float(row["p_wilcoxon"].iloc[0])), ha="center", va="top", fontsize=8)
        a2.set_xticks(range(n))
        a2.set_xticklabels([f"F{k + 1}" for k in range(n)])
        a2.set_ylabel("% de los ciclos del periodo")
        a2.set_title("Proporción de cada familia: antes (liso) vs después (rayado)")
        fig.tight_layout()
        fig.savefig(fn_out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def plot_changes_recurrence(stats, fn_out, dpi=150):
    """Cambios/recurrencia antes vs después (por evento), racha media, recurrencia por familia y matrices de transición."""
    raw, n = stats["raw"], stats["raw"]["n_families"]
    ids = raw["ids"]
    summ = stats["resumen"]
    cols = _colors(n)

    def paired(ax, f, title, ylabel, metric):
        b = np.array([f(raw["per_event"][(i, "antes")]) for i in ids], float)
        a = np.array([f(raw["per_event"][(i, "despues")]) for i in ids], float)
        for x0, x1 in zip(b, a):
            if np.isfinite(x0) and np.isfinite(x1):
                ax.plot([0, 1], [x0, x1], color="0.6", lw=0.9, marker="o", ms=3)
        mb, mx = np.nanmean(b) if np.isfinite(b).any() else np.nan, np.nanmean(a) if np.isfinite(a).any() else np.nan
        ax.plot([0, 1], [mb, mx], color="k", lw=3, marker="s", ms=7)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["antes", "después"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylabel(ylabel)
        row = summ[(summ["metrica"] == metric) & (summ["familia"] == "todas")]
        ax.set_title(title + (f"\n{_p_text(float(row['p_wilcoxon'].iloc[0]))}" if len(row) else ""), fontsize=10)

    def matrix(ax, M, title, vmax=1.0, cmap="viridis", vmin=0.0):
        out_n = M.sum(axis=1, keepdims=True)
        P = np.where(out_n > 0, M / np.maximum(out_n, 1), np.nan)
        im = ax.imshow(P, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels([f"F{k + 1}" for k in range(n)]); ax.set_yticklabels([f"F{k + 1}" for k in range(n)])
        ax.set_xlabel("Familia del ciclo siguiente"); ax.set_ylabel("Familia del ciclo actual")
        ax.set_title(title, fontsize=10)
        if n <= 8:
            for i in range(n):
                for j in range(n):
                    if np.isfinite(P[i, j]):
                        ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=7,
                                color="w" if (P[i, j] - vmin) / (vmax - vmin + 1e-9) < 0.6 else "k")
        return im, P

    with plt.style.context("default"):
        fig, axes = plt.subplots(2, 3, figsize=(15, 9.4))
        paired(axes[0, 0], lambda m: m["frac_change"] * 100, "Cambios de familia entre ciclos consecutivos",
               "% de transiciones que son cambio (el resto es recurrencia)", "frac_cambios")
        paired(axes[0, 1], lambda m: m["mean_run"], "Racha media (ciclos seguidos de la misma familia)", "ciclos", "racha_media")
        ax = axes[0, 2]
        w = 0.38
        for k in range(n):
            for per, off, hatch, al in (("antes", -w / 2, "", 0.85), ("despues", w / 2, "//", 0.55)):
                v = np.array([raw["per_event"][(i, per)]["rec_fam"][k] for i in ids], float) * 100
                mu, se = _mean_sem(v)
                ax.bar(k + off, mu, w, color=cols[k], hatch=hatch, edgecolor="k", alpha=al,
                       yerr=se if np.isfinite(se) else None, capsize=3)
        ax.set_xticks(range(n)); ax.set_xticklabels([f"F{k + 1}" for k in range(n)])
        ax.set_ylabel("% de veces que, tras esa familia, se repite")
        ax.set_title("Recurrencia de cada familia: antes (liso) vs después (rayado)", fontsize=10)

        im, Pb = matrix(axes[1, 0], raw["pooled"]["antes"], "Transiciones ANTES (todos los eventos)")
        im, Pa = matrix(axes[1, 1], raw["pooled"]["despues"], "Transiciones DESPUÉS (todos los eventos)")
        fig.colorbar(im, ax=axes[1, :2], fraction=0.03, pad=0.02, label="P(siguiente | actual)")
        D = Pa - Pb
        lim = max(0.05, float(np.nanmax(np.abs(D)))) if np.isfinite(D).any() else 0.1
        im2 = axes[1, 2].imshow(D, vmin=-lim, vmax=lim, cmap="RdBu_r")
        axes[1, 2].set_xticks(range(n)); axes[1, 2].set_yticks(range(n))
        axes[1, 2].set_xticklabels([f"F{k + 1}" for k in range(n)]); axes[1, 2].set_yticklabels([f"F{k + 1}" for k in range(n)])
        axes[1, 2].set_title("Diferencia (después - antes)", fontsize=10)
        axes[1, 2].set_xlabel("Familia del ciclo siguiente")
        fig.colorbar(im2, ax=axes[1, 2], fraction=0.046, pad=0.04)
        fig.suptitle("Cambios y recurrencia entre familias alrededor de los eventos", fontsize=12)
        fig.savefig(fn_out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
