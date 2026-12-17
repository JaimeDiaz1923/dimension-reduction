#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interfaz gráfica para el pipeline de trayectorias neuronales.

No hace el análisis por sí misma: arma el comando de `run_pipeline.py` a partir de lo
que eliges en pantalla y lo ejecuta, mostrando el avance en vivo. Así todas las funciones
del programa siguen siendo las de siempre, y el botón "Ver comando" te enseña el comando
equivalente por si algún día quieres correrlo desde la terminal.

Uso:   python gui.py        (o doble clic en iniciar_gui.bat en Windows)
Solo usa la biblioteca estándar de Python (tkinter); no necesita instalar nada extra.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_DIR = Path(__file__).resolve().parent
PIPELINE = APP_DIR / "run_pipeline.py"
CONFIG_FILE = APP_DIR / "gui_config.json"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


# ---------------------------------------------------------------------------
# Definición de TODAS las opciones (una sola tabla: de aquí salen los controles,
# los textos de ayuda, los valores por defecto y el comando)
# ---------------------------------------------------------------------------
def O(key, kind, label, help="", default=None, initial="__same__", when=None, filetypes=None,
      choices=None, flag="__auto__"):
    return dict(key=key, kind=kind, label=label, help=help, default=default,
                initial=default if initial == "__same__" else initial, when=when,
                filetypes=filetypes, choices=choices,
                flag=(f"--{key}" if flag == "__auto__" else flag))


CSV_T = [("CSV", "*.csv"), ("Todos los archivos", "*.*")]
TSV_T = [("TSV", "*.tsv"), ("Todos los archivos", "*.*")]
EXE_T = [("ffmpeg", "ffmpeg.exe"), ("Todos los archivos", "*.*")]

OPTIONS = {o["key"]: o for o in [
    # --- Datos ---
    O("csv", "file", "Archivo CSV (neuronas × tiempo)", "Matriz binaria: una fila por neurona, una columna por bin de tiempo.", when="csv", filetypes=CSV_T, default=""),
    O("dt", "float", "Duración de cada columna (s)", "Ej.: 0.001 si cada columna del CSV es 1 ms.", when="csv", default=""),
    O("neuron_id_col", "check", "La primera columna del CSV es el ID de la neurona", "Actívalo solo si tu CSV trae un identificador al inicio de cada fila.", when="csv", default=False),
    O("ks_dir", "dir", "Carpeta de Kilosort", "Carpeta con spike_times.npy, spike_clusters.npy, cluster_KSLabel.tsv y cluster_group.tsv (y params.py si existe).", when="ks", default=""),
    O("ks_fs", "float", "Frecuencia de muestreo (Hz)", "Opcional. Si lo dejas vacío se lee de params.py; si no existe, se usan 30000 Hz.", when="ks", default=""),
    O("ks_labels_tsv", "file", "cluster_KSLabel.tsv (si está en otra carpeta)", "Opcional: solo si el archivo no está dentro de la carpeta de Kilosort.", when="ks", filetypes=TSV_T, default=""),
    O("ks_group_tsv", "file", "cluster_group.tsv (si está en otra carpeta)", "Opcional. Sus etiquetas actualizadas sobreescriben a las de cluster_KSLabel.tsv. Solo se usan las neuronas 'good'.", when="ks", filetypes=TSV_T, default=""),
    O("evt_file", "file", "Archivo de eventos", "Opcional. Si lo das, la trayectoria y las familias se calculan UNA vez con todo el registro y las gráficas/videos se entregan por evento, solo alrededor de cada uno.", filetypes=[("Eventos", "*.op1 *.evt *.txt"), ("Todos los archivos", "*.*")], default=""),
    O("evt_unit", "combo", "Unidad de los tiempos del archivo", "ms = milisegundos (lo habitual), s = segundos, samples = muestras.", when="evt", choices=["ms", "s", "samples"], default="ms"),
    O("win_before", "float", "Segundos ANTES de cada evento", "Cuánto mostrar antes de cada evento.", when="evt", default=100.0),
    O("win_after", "float", "Segundos DESPUÉS de cada evento", "Cuánto mostrar después de cada evento.", when="evt", default=100.0),
    O("evt_index", "text", "Solo estos eventos (ej.: 1 3 5)", "Opcional. Números desde 1, en el orden del archivo. Vacío = todos los eventos.", when="evt", default=""),
    O("also_full_record", "check", "Generar también las salidas de todo el tramo analizado", "Además de las carpetas por evento, genera las gráficas y videos del tramo completo en la carpeta raíz (pueden ser muy largos).", when="evt", default=False),
    O("resp_csv", "file", "Archivo CSV de respiración", "Opcional: UNA columna. Si lo das, la respiración reemplaza a la actividad poblacional como señal de referencia (método original de Bush).", filetypes=CSV_T, default=""),
    O("resp_dt", "float", "Duración de cada fila de respiración (s)", "Obligatorio con respiración. Ej.: 0.05 si tus datos vienen cada 50 ms.", when="resp", default=""),
    O("resp_t0", "float", "Tiempo de la primera fila (s)", "Cámbialo solo si la respiración no empieza en t = 0.", when="resp", default=0.0),
    O("outdir", "dir", "Carpeta de resultados", "Aquí se guardan todos los archivos. Si no existe, se crea.", default="resultados"),
    # --- Análisis ---
    O("dimred_method", "combo", "Método de reducción de dimensionalidad", "PCA es el más rápido. UMAP, Isomap, LTSA y t-SNE son no lineales y bastante más lentos.", choices=["pca", "umap", "isomap", "ltsa", "tsne"], default="pca"),
    O("ndims", "int", "Número de dimensiones a calcular", "Se calculan N dimensiones; el video usa solo 3 (ver 'Dimensiones a graficar'). Con t-SNE usa 3.", default=10),
    O("pca_t0", "float", "Ajustar el modelo desde (s)", "Opcional. Con UMAP/Isomap/LTSA conviene ajustar en un tramo corto para ir más rápido. No aplica a t-SNE.", default=""),
    O("pca_tf", "float", "Ajustar el modelo hasta (s)", "Opcional. Fin del tramo de ajuste.", default=""),
    O("dimred_n_neighbors", "int", "Vecinos (UMAP / Isomap / LTSA)", "Tamaño de la vecindad local.", default=15),
    O("dimred_perplexity", "float", "Perplejidad (t-SNE)", "Aproximadamente, cuántos vecinos considera cada punto.", default=30.0),
    O("umap_parallel", "check", "UMAP en paralelo (más rápido, pero NO reproducible)", "Usa todos los núcleos, pero cada corrida da una proyección distinta.", default=False),
    O("pop_binsize", "float", "Bin de la señal poblacional (s)", "Tamaño de bin de la señal de referencia.", default=0.01),
    O("pop_sigma", "float", "Suavizado de la señal poblacional (s)", "Sigma del filtro gaussiano de la señal de referencia.", default=0.05),
    O("pca_binsize", "float", "Bin para la trayectoria (s)", "Súbelo (p.ej. 0.01) si te quedas sin memoria RAM.", default=0.005),
    O("pca_sigma", "float", "Suavizado para la trayectoria (s)", "Sigma del filtro gaussiano previo a la reducción de dimensionalidad.", default=0.01),
    O("no_phase", "check", "Correr SIN fases", "Omite la fase de Hilbert, la coherencia y la estadística circular. El video se colorea por tiempo y la segmentación pasa a 'ráfagas'.", default=False),
    O("phase_band", "special", "Banda para la fase (Hz)", "Opcional: si lo dejas vacío se detecta sola. Si tu fase se ve ruidosa, indica la banda de tu ritmo.", default=""),
    O("coh_nperseg", "int", "Ventana de la coherencia (muestras)", "Opcional. Normalmente no hace falta tocarla.", default=""),
    O("angular_hist", "check", "Histograma angular de fase preferida (como en el artículo de Bush)", "Gráfica circular: ángulo = fase, radio = nº de neuronas cuya fase preferida cae en ese bin. Se genera con todos los ciclos y, en la Pasada 2 (con familias), también uno POR FAMILIA: cada neurona recalcula su fase preferida con los spikes de los ciclos de esa familia. Con la fase por eventos depende de que las ráfagas se detecten bien: revisa en el registro cuántos ciclos detectó y ajusta la distancia mínima entre picos (pestaña 3).", default=False),
    O("angular_phase", "combo", "Fase usada", "event: la del artículo (0 = inicio de la ráfaga, π = fin, de -π a 0 = entre ráfagas). hilbert: la fase de Hilbert (no disponible con «Correr SIN fases»; solo histograma global, sin familias).", when="angular", choices=["event", "hilbert"], default="event"),
    O("angular_hist_bins", "int", "Bins angulares del histograma", "24 bins = 15 grados cada uno.", when="angular", default=24),
    O("angular_pref", "combo", "Qué es la «fase preferida»", "peak: fase del máximo de la curva de sintonía de la neurona. vector: fase de su vector medio (más estable si hay pocos spikes, p.ej. en una familia pequeña).", when="angular", choices=["peak", "vector"], default="peak"),
    O("angular_alpha", "float", "Solo neuronas «fásicas»: p de Rayleigh <", "Significancia estadística mínima para contar una neurona.", when="angular", default=0.001),
    O("angular_min_L", "float", "…y selectividad L (0 a 1) de al menos", "L = 0: sin preferencia de fase; L = 1: dispara en una sola fase.", when="angular", default=0.1),
    O("angular_extras", "check", "Además: curvas de sintonía polares por neurona y teselación del ciclo", "Curvas polares de neuronas de ejemplo (radio = tasa normalizada) y la teselación del ciclo por las neuronas fásicas.", when="angular", default=False),
    O("flatten_bursts", "check", "Ver la actividad BAJA: aplanar las ráfagas antes de la trayectoria", "Reemplaza las ráfagas de actividad alta por una línea constante, solo para calcular la trayectoria. La fase y la coherencia siguen usando la actividad real.", default=False),
    O("flatten_mode", "combo", "Cómo rellenar las ráfagas aplanadas", "baseline_median: cada neurona a su mediana fuera de ráfagas. pre_burst: al valor justo antes de empezar. zero: a cero.", choices=["baseline_median", "pre_burst", "zero"], default="baseline_median"),
    # --- Familias ---
    O("segmentation", "combo", "Qué se compara entre sí", "burst = solo la subida y bajada de cada ráfaga (recomendado). cycle = el ciclo completo entre reinicios de fase.", choices=["cycle", "burst"], default="cycle", initial="burst"),
    O("skip_families", "check", "No calcular familias", "Omite todo el paso de familias de curvas.", default=False),
    O("burst_min_peak_frac", "float", "Altura mínima de una ráfaga (fracción del pico máximo)", "Descarta picos más bajos que esta fracción del pico más alto de toda la grabación. Súbelo si se cuelan rebotes de ruido como familias.", default=0.3, initial=0.4),
    O("burst_min_peak_height", "float", "…o altura mínima absoluta", "Opcional: umbral en las unidades de tu señal. Si das ambos, se usa el más estricto.", default=""),
    O("burst_threshold_frac", "float", "A qué altura del pico empieza/termina la ráfaga (0-1)", "0.5 = a media altura.", default=0.5),
    O("burst_min_distance", "float", "Distancia mínima entre picos (s)", "Evita contar dos veces el mismo pico.", default=0.3),
    O("burst_min_duration", "float", "Duración mínima de una ráfaga (s)", "Descarta ráfagas más cortas que esto.", default=0.05),
    O("event_stats", "check", "Estadística de familias antes y después de cada evento", "Aparición de cada familia, cambios entre familias, recurrencia (que tras una familia vuelva la misma) y matrices de transición, antes y después de cada evento. Guarda un Excel, CSV y dos gráficas. Necesita un archivo de eventos (pestaña 1) y la Pasada 2 con el número de familias.", when="evt", default=False),
    O("evstats_bin", "float", "Ancho de bin del perfil alrededor del evento (s)", "Resolución temporal de la gráfica de aparición de cada familia alrededor del evento.", when="evt", default=10.0),
    O("n_families", "int", "Número de familias", "Lo decides mirando el dendrograma de la Pasada 1 (fig_family_dendrogram.png). Solo se usa en la Pasada 2.", default=""),
    O("family_min_arclength_frac", "float", "Longitud de arco mínima (fracción de la mediana)", "Descarta ciclos/ráfagas casi inmóviles (que forman familias falsas). Súbelo si aún se cuela ruido.", default=0.25),
    O("family_min_arclength", "float", "…o longitud de arco mínima absoluta", "Opcional: valor absoluto en las unidades de la proyección.", default=""),
    O("family_pair_size", "int", "Familias por video", "Con 2 salen videos en pares (paneles más grandes). 1 = un video por familia.", default=2, initial=3),
    O("family_normalize_scale", "check", "Comparar solo la forma (ignorar el tamaño)", "Normaliza la amplitud de cada ciclo antes de agrupar.", default=False),
    O("family_resample_points", "int", "Puntos por curva al comparar", "Cada curva se re-muestrea a este número de puntos.", default=50),
    O("family_min_cycle_len", "int", "Muestras mínimas por ciclo", "Descarta ciclos más cortos que esto.", default=5),
    # --- Videos y rendimiento ---
    O("skip_animation", "check", "No generar videos", "Solo gráficas y tablas (mucho más rápido).", default=False),
    O("frame_step", "float", "Salto entre cuadros del video (s)", "Más grande = menos cuadros = video más rápido de generar. Con grabaciones largas usa 0.1 a 0.2.", default=0.02, initial=0.15),
    O("fps", "int", "Cuadros por segundo del video", "", default=30),
    O("trail_seconds", "float", "Cola opaca de la trayectoria (s)", "", default=1.0),
    O("history_seconds", "float", "Historial tenue visible (s)", "", default=15.0),
    O("no_rotate", "check", "No rotar la cámara 3D", "", default=False),
    O("video_dpi", "int", "Resolución del video (dpi)", "Opcional. Bajarla (p.ej. 100) acelera el render.", default=""),
    O("anim_dims", "text", "Dimensiones a graficar", "Dos o tres números desde 0, ej.: 0 1 2.", default="0 1 2"),
    O("anim_t0", "float", "Video desde (s)", "Opcional (sin eventos): recorta el video a un tramo.", default=""),
    O("anim_tf", "float", "Video hasta (s)", "Opcional (sin eventos): fin del tramo.", default=""),
    O("n_jobs", "int", "Hilos de cálculo (-1 = todos)", "Reparte el suavizado, la coherencia e Isomap/LTSA/t-SNE entre los núcleos. El resultado es idéntico.", default=-1),
    O("workers", "int", "Videos en paralelo", "Cuántos videos se renderizan a la vez (uno por proceso). Es lo que más acelera con muchos eventos. Cada proceso usa ~0.5-1 GB de RAM.", default=1),
    O("ffmpeg_path", "file", "Ruta de ffmpeg.exe", "Opcional. Si lo dejas vacío se busca ffmpeg en el sistema. Aquí lo indicas sin editar código.", filetypes=EXE_T, default="", flag=None),
]}

TABS = [
    ("1. Datos", [
        ("Fuente de los datos", ["__source__", "csv", "dt", "neuron_id_col", "ks_dir", "ks_fs", "ks_labels_tsv", "ks_group_tsv"]),
        ("Eventos (opcional): ver solo la ventana alrededor de cada evento",
         ["evt_file", "evt_unit", "win_before", "win_after", "evt_index", "also_full_record"]),
        ("Respiración (opcional)", ["resp_csv", "resp_dt", "resp_t0"]),
        ("Resultados", ["outdir"]),
    ]),
    ("2. Análisis", [
        ("Reducción de dimensionalidad", ["dimred_method", "ndims", "pca_t0", "pca_tf", "dimred_n_neighbors", "dimred_perplexity", "umap_parallel"]),
        ("Señal de referencia y suavizado", ["pop_binsize", "pop_sigma", "pca_binsize", "pca_sigma"]),
        ("Fase y coherencia", ["no_phase", "phase_band", "coh_nperseg"]),
        ("Histograma angular de fase preferida (estilo Bush)", ["angular_hist", "angular_phase", "angular_hist_bins", "angular_pref", "angular_alpha", "angular_min_L", "angular_extras"]),
        ("Actividad baja (manifold)", ["flatten_bursts", "flatten_mode"]),
    ]),
    ("3. Familias", [
        ("Segmentación", ["segmentation", "skip_families"]),
        ("Detección de ráfagas (ruido)", ["burst_min_peak_frac", "burst_min_peak_height", "burst_threshold_frac", "burst_min_distance", "burst_min_duration"]),
        ("Estadística de familias por evento (antes vs después)", ["event_stats", "evstats_bin"]),
        ("Familias", ["family_min_arclength_frac", "family_min_arclength", "family_pair_size",
                      "family_normalize_scale", "family_resample_points", "family_min_cycle_len"]),
    ]),
    ("4. Videos y rendimiento", [
        ("Videos", ["skip_animation", "frame_step", "fps", "trail_seconds", "history_seconds", "no_rotate",
                    "video_dpi", "anim_dims", "anim_t0", "anim_tf"]),
        ("Rendimiento", ["n_jobs", "workers", "ffmpeg_path"]),
    ]),
]

MODES = {
    "p1": ("Pasada 1 — analizar y ver el dendrograma (rápido, sin videos)",
           "Calcula la trayectoria y genera el dendrograma para que decidas cuántas familias hay. No genera videos."),
    "p2": ("Pasada 2 — generar las familias, las gráficas y los videos",
           "Escribe a la derecha el número de familias que decidiste con el dendrograma. Genera todo, incluidos los videos."),
    "quick": ("Solo trayectoria y estadística (sin familias ni videos)",
              "Calcula la trayectoria, la fase y la coherencia y guarda las figuras básicas."),
}

LIST_KEYS = {"evt_index", "anim_dims"}
NOT_IN_GENERIC = {"phase_band", "n_families", "ffmpeg_path", "evt_index", "anim_dims"}


# ---------------------------------------------------------------------------
# Construcción del comando (lógica pura, sin interfaz: fácil de probar)
# ---------------------------------------------------------------------------
def initial_values(source="ks"):
    v = {k: (o["initial"] if o["kind"] == "check" else str(o["initial"] if o["initial"] is not None else ""))
         for k, o in OPTIONS.items()}
    v["phase_band_low"] = ""
    v["phase_band_high"] = ""
    v["source"] = source
    v["mode"] = "p1"
    return v


def _is_active(o, v):
    w = o["when"]
    if w == "csv":
        return v["source"] == "csv"
    if w == "ks":
        return v["source"] == "ks"
    if w == "evt":
        return bool(str(v.get("evt_file", "")).strip())
    if w == "resp":
        return bool(str(v.get("resp_csv", "")).strip())
    if w == "angular":
        return bool(v.get("angular_hist"))
    return True


def _num(v, key, errors):
    o = OPTIONS[key]
    s = str(v.get(key, "")).strip().replace(",", ".")
    if s == "":
        return None
    try:
        return int(s) if o["kind"] == "int" else float(s)
    except ValueError:
        errors.append(f"«{o['label']}» debe ser un número (escribiste «{s}»).")
        return None


def _ints(text, label, errors):
    try:
        return [int(t) for t in re.split(r"[,\s]+", str(text).strip()) if t != ""]
    except ValueError:
        errors.append(f"«{label}» debe contener solo números enteros separados por espacios.")
        return None


def build_args(v, mode):
    """Devuelve (lista_de_argumentos_para_run_pipeline, lista_de_errores)."""
    errors, args = [], []

    def need_file(key, what):
        p = str(v.get(key, "")).strip()
        if not p:
            errors.append(f"Elige {what}.")
        elif not Path(p).expanduser().is_file():
            errors.append(f"No existe el archivo: {p}")

    # fuente de datos y requisitos
    if v["source"] == "csv":
        need_file("csv", "el archivo CSV de la matriz neuronas × tiempo")
        if _num(v, "dt", errors) is None and not any("«Duración de cada columna" in e for e in errors):
            errors.append("Indica la duración de cada columna del CSV (por ejemplo 0.001).")
    else:
        d = str(v.get("ks_dir", "")).strip()
        if not d:
            errors.append("Elige la carpeta de Kilosort.")
        elif not Path(d).expanduser().is_dir():
            errors.append(f"No existe la carpeta de Kilosort: {d}")
    if str(v.get("evt_file", "")).strip():
        need_file("evt_file", "el archivo de eventos")
    if str(v.get("resp_csv", "")).strip():
        need_file("resp_csv", "el archivo de respiración")
        if _num(v, "resp_dt", errors) is None and not any("«Duración de cada fila" in e for e in errors):
            errors.append("Con respiración debes indicar la duración de cada fila (por ejemplo 0.05).")
    if not str(v.get("outdir", "")).strip():
        errors.append("Indica la carpeta de resultados.")

    # opciones genéricas, en el orden de la tabla
    for key, o in OPTIONS.items():
        if key in NOT_IN_GENERIC or not _is_active(o, v):
            continue
        if key == "outdir":
            outdir = Path(str(v["outdir"]).strip() or "resultados").expanduser()
            if not outdir.is_absolute():
                outdir = APP_DIR / outdir
            args += ["--outdir", str(outdir)]
            continue
        kind = o["kind"]
        if kind == "check":
            if v.get(key):
                args.append(o["flag"])
        elif kind in ("int", "float"):
            val = _num(v, key, errors)
            if val is None:
                continue
            if o["default"] not in ("", None) and abs(float(val) - float(o["default"])) < 1e-12:
                continue
            args += [o["flag"], format(val, ".10g") if kind == "float" else str(val)]
        elif kind == "combo":
            if str(v.get(key, "")) != str(o["default"]):
                args += [o["flag"], str(v[key])]
        else:  # file, dir, text
            s = str(v.get(key, "")).strip()
            if s:
                if kind in ("file",) and key not in ("csv", "evt_file", "resp_csv", "ffmpeg_path"):
                    need_file(key, o["label"])
                args += [o["flag"], s]

    # listas
    if str(v.get("evt_index", "")).strip() and str(v.get("evt_file", "")).strip():
        idx = _ints(v["evt_index"], OPTIONS["evt_index"]["label"], errors)
        if idx:
            args += ["--evt_index", *map(str, idx)]
    dims = _ints(v.get("anim_dims", ""), OPTIONS["anim_dims"]["label"], errors)
    if dims is not None:
        if len(dims) not in (2, 3):
            errors.append("«Dimensiones a graficar» debe tener 2 o 3 números (por ejemplo 0 1 2).")
        elif dims != [0, 1, 2]:
            args += ["--anim_dims", *map(str, dims)]
    lo, hi = str(v.get("phase_band_low", "")).strip(), str(v.get("phase_band_high", "")).strip()
    if lo or hi:
        try:
            lo_f, hi_f = float(lo.replace(",", ".")), float(hi.replace(",", "."))
            if lo_f >= hi_f:
                errors.append("En la banda de fase, «desde» debe ser menor que «hasta».")
            else:
                args += ["--phase_band", format(lo_f, ".10g"), format(hi_f, ".10g")]
        except ValueError:
            errors.append("La banda de fase necesita dos números: desde y hasta (Hz).")

    # modo de ejecución
    if mode == "p2":
        nf = _num(v, "n_families", errors)
        if nf is None:
            if not any("«Número de familias»" in e for e in errors):
                errors.append("Para la Pasada 2 escribe el «Número de familias» (junto a la Pasada 2), "
                              "o usa la Pasada 1 para ver primero el dendrograma.")
        elif nf < 2:
            errors.append("El número de familias debe ser 2 o más.")
        else:
            args += ["--n_families", str(nf)]
        if v.get("skip_families"):
            errors.append("En la Pasada 2 no puedes marcar «No calcular familias».")
    else:
        for flag in (["--skip_animation"] if mode == "p1" else ["--skip_animation", "--skip_families"]):
            if flag not in args:
                args.append(flag)
    return args, errors


def python_exe():
    exe = sys.executable
    if os.name == "nt" and exe.lower().endswith("pythonw.exe"):
        cand = exe[: -len("pythonw.exe")] + "python.exe"
        if os.path.exists(cand):
            return cand
    return exe


def format_command(cmd):
    return subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(
        c if re.fullmatch(r"[\w@%+=:,./-]+", c) else "'" + c.replace("'", "'\\''") + "'" for c in cmd)


CHECK_SCRIPT = r'''
import importlib, sys
print("Python", sys.version.split()[0])
for m, nice in [("numpy", "numpy"), ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("pandas", "pandas"),
                ("matplotlib", "matplotlib"), ("umap", "umap-learn (solo si usas el método UMAP)")]:
    try:
        mod = importlib.import_module(m)
        print("  OK     ", nice, getattr(mod, "__version__", ""))
    except Exception:
        print("  FALTA  ", nice, "  ->  pip install", nice.split()[0])
'''


# ---------------------------------------------------------------------------
# Widgets auxiliares
# ---------------------------------------------------------------------------
class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text, self.tip, self._job = widget, text, None, None
        if text:
            widget.bind("<Enter>", self._schedule, add="+")
            widget.bind("<Leave>", self._hide, add="+")
            widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._hide()
        self._job = self.widget.after(450, self._show)

    def _show(self):
        x, y = self.widget.winfo_rootx() + 20, self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", wraplength=380, background="#ffffe0",
                 relief="solid", borderwidth=1, padx=6, pady=4).pack()

    def _hide(self, _e=None):
        if self._job:
            self.widget.after_cancel(self._job)
            self._job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        for w in (self.canvas, self.inner):
            w.bind("<Enter>", self._bind_wheel)
            w.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _e):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))

    def _unbind_wheel(self, _e):
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(ev)

    def _on_wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120) * 2 or (-2 if e.delta > 0 else 2), "units")


# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Trayectorias neuronales")
        win_h = max(640, min(960, self.winfo_screenheight() - 90))
        self._tab_h = max(250, win_h - 520)
        self.geometry(f"1040x{win_h}")
        self.minsize(900, 620)
        self.vars, self.widgets = {}, {}
        self.proc = None
        self.q = queue.Queue()
        self.video_total = 0
        self.video_done = 0
        self.stopped = False

        self._style()
        self._menu()
        ttk.Label(self, text="Trayectorias neuronales", font=("Segoe UI", 15, "bold")).pack(anchor="w", padx=14, pady=(10, 0))
        ttk.Label(self, text="Elige tus datos, ajusta lo que necesites y pulsa Ejecutar. Pasa el cursor sobre cualquier opción para ver qué hace.",
                  foreground="#555").pack(anchor="w", padx=14, pady=(0, 6))
        self._tabs()
        self._run_bar()
        self._log_area()

        self.vars["source"] = self.vars.get("source") or tk.StringVar(value="ks")
        self._load_config(CONFIG_FILE, silent=True)
        self._update_states()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll)

    # ---------- construcción ----------
    def _style(self):
        st = ttk.Style(self)
        for theme in ("vista", "clam"):
            if theme in st.theme_names():
                st.theme_use(theme)
                break
        st.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))
        st.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        try:
            self.option_add("*Font", "{Segoe UI} 10")
        except tk.TclError:
            pass

    def _menu(self):
        bar = tk.Menu(self)
        m = tk.Menu(bar, tearoff=0)
        m.add_command(label="Guardar configuración como…", command=self._save_as)
        m.add_command(label="Cargar configuración…", command=self._load_from)
        m.add_command(label="Restablecer valores iniciales", command=self._reset)
        m.add_separator()
        m.add_command(label="Salir", command=self._on_close)
        bar.add_cascade(label="Archivo", menu=m)
        h = tk.Menu(bar, tearoff=0)
        h.add_command(label="¿Cómo se usa?", command=self._howto)
        h.add_command(label="Revisar instalación", command=self._check_install)
        bar.add_cascade(label="Ayuda", menu=h)
        self.config(menu=bar)

    def _tabs(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=False, padx=10, pady=4)
        self.nb = nb
        for title, sections in TABS:
            page = ScrollableFrame(nb)
            nb.add(page, text=f"  {title}  ")
            page.inner.columnconfigure(0, weight=1)
            for r, (sec_title, keys) in enumerate(sections):
                lf = ttk.LabelFrame(page.inner, text=sec_title)
                lf.grid(row=r, column=0, sticky="ew", padx=8, pady=6)
                lf.columnconfigure(1, weight=1)
                row = 0
                for key in keys:
                    if key == "__source__":
                        self._source_row(lf, row)
                    elif key == "phase_band":
                        self._phase_band_row(lf, row)
                    else:
                        self._field(lf, row, key)
                    row += 1
        nb.configure(height=self._tab_h)

    def _source_row(self, parent, row):
        var = tk.StringVar(value="ks")
        self.vars["source"] = var
        fr = ttk.Frame(parent)
        fr.grid(row=row, column=0, columnspan=3, sticky="w", padx=8, pady=4)
        ttk.Radiobutton(fr, text="Carpeta de Kilosort (spike_times.npy, spike_clusters.npy…)", value="ks",
                        variable=var, command=self._update_states).pack(side="left", padx=(0, 18))
        ttk.Radiobutton(fr, text="Matriz CSV neuronas × tiempo", value="csv",
                        variable=var, command=self._update_states).pack(side="left")

    def _phase_band_row(self, parent, row):
        o = OPTIONS["phase_band"]
        lab = ttk.Label(parent, text=o["label"])
        lab.grid(row=row, column=0, sticky="w", padx=(8, 6), pady=3)
        fr = ttk.Frame(parent)
        fr.grid(row=row, column=1, sticky="w")
        self.vars["phase_band_low"], self.vars["phase_band_high"] = tk.StringVar(), tk.StringVar()
        ttk.Label(fr, text="desde").pack(side="left")
        e1 = ttk.Entry(fr, textvariable=self.vars["phase_band_low"], width=8)
        e1.pack(side="left", padx=4)
        ttk.Label(fr, text="hasta").pack(side="left")
        e2 = ttk.Entry(fr, textvariable=self.vars["phase_band_high"], width=8)
        e2.pack(side="left", padx=4)
        ttk.Label(fr, text="Hz  (vacío = automática)").pack(side="left")
        for w in (lab, e1, e2):
            Tooltip(w, o["help"])
        self.widgets["phase_band"] = [lab, e1, e2]

    def _field(self, parent, row, key):
        o = OPTIONS[key]
        kind = o["kind"]
        if kind == "check":
            var = tk.BooleanVar(value=bool(o["initial"]))
            cb = ttk.Checkbutton(parent, text=o["label"], variable=var)
            cb.grid(row=row, column=0, columnspan=3, sticky="w", padx=8, pady=3)
            Tooltip(cb, o["help"])
            self.vars[key], self.widgets[key] = var, [cb]
            if key == "angular_hist":
                var.trace_add("write", lambda *_: self._update_states())
            return
        var = tk.StringVar(value="" if o["initial"] is None else str(o["initial"]))
        lab = ttk.Label(parent, text=o["label"])
        lab.grid(row=row, column=0, sticky="w", padx=(8, 6), pady=3)
        ws = [lab]
        if kind in ("file", "dir", "text"):
            ent = ttk.Entry(parent, textvariable=var)
            ent.grid(row=row, column=1, sticky="ew", pady=3)
            ws.append(ent)
            if kind in ("file", "dir"):
                btn = ttk.Button(parent, text="Examinar…", command=lambda k=key: self._browse(k))
                btn.grid(row=row, column=2, padx=8)
                ws.append(btn)
        elif kind in ("int", "float"):
            ent = ttk.Entry(parent, textvariable=var, width=14)
            ent.grid(row=row, column=1, sticky="w", pady=3)
            ws.append(ent)
        elif kind == "combo":
            ent = ttk.Combobox(parent, textvariable=var, values=o["choices"], state="readonly", width=20)
            ent.grid(row=row, column=1, sticky="w", pady=3)
            ws.append(ent)
        for w in ws[:2]:
            Tooltip(w, o["help"])
        self.vars[key], self.widgets[key] = var, ws
        if key in ("evt_file", "resp_csv"):
            var.trace_add("write", lambda *_: self._update_states())

    def _run_bar(self):
        box = ttk.LabelFrame(self, text="¿Qué quieres hacer?")
        box.pack(fill="x", padx=10, pady=(4, 2))
        self.vars["mode"] = tk.StringVar(value="p1")
        self.vars["n_families"] = tk.StringVar(value="")
        for k, (title, _) in MODES.items():
            row = ttk.Frame(box)
            row.pack(anchor="w", fill="x", padx=10, pady=1)
            ttk.Radiobutton(row, text=title, value=k, variable=self.vars["mode"],
                            command=self._update_mode_text).pack(side="left")
            if k == "p2":
                ttk.Label(row, text="   Número de familias:").pack(side="left")
                ent = ttk.Entry(row, textvariable=self.vars["n_families"], width=5)
                ent.pack(side="left", padx=4)
                Tooltip(ent, OPTIONS["n_families"]["help"])
        self.mode_note = ttk.Label(box, text="", foreground="#555", wraplength=980)
        self.mode_note.pack(anchor="w", padx=30, pady=(0, 4))

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=10, pady=4)
        self.btn_run = ttk.Button(bar, text="▶  Ejecutar", style="Accent.TButton", command=self._run)
        self.btn_run.pack(side="left")
        self.btn_stop = ttk.Button(bar, text="■  Detener", command=self._stop, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        ttk.Button(bar, text="Ver comando", command=self._show_command).pack(side="left", padx=6)
        ttk.Button(bar, text="Abrir carpeta de resultados", command=self._open_results).pack(side="left", padx=6)
        ttk.Button(bar, text="Revisar instalación", command=self._check_install).pack(side="left", padx=6)
        self._update_mode_text()

        prog = ttk.Frame(self)
        prog.pack(fill="x", padx=10)
        self.pb = ttk.Progressbar(prog, mode="indeterminate")
        self.pb.pack(fill="x")
        self.status = ttk.Label(prog, text="Listo para ejecutar.")
        self.status.pack(anchor="w", pady=(2, 4))

    def _log_area(self):
        fr = ttk.LabelFrame(self, text="Registro")
        fr.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.log = tk.Text(fr, height=10, wrap="word", state="disabled", background="#fafafa",
                           font=("Consolas", 9), borderwidth=0)
        sb = ttk.Scrollbar(fr, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.tag_configure("error", foreground="#c62828")
        self.log.tag_configure("warn", foreground="#b26a00")
        self.log.tag_configure("ok", foreground="#2e7d32")
        self.log.tag_configure("stage", foreground="#1565c0", font=("Consolas", 9, "bold"))
        self.log.tag_configure("info", foreground="#455a64")
        clear = ttk.Button(fr, text="Limpiar", command=self._clear_log)
        clear.place(relx=1.0, rely=0.0, x=-26, y=2, anchor="ne")

    # ---------- estado de los controles ----------
    def values(self):
        v = {k: (var.get()) for k, var in self.vars.items()}
        return v

    def _update_mode_text(self):
        self.mode_note.configure(text=MODES[self.vars["mode"].get()][1])

    def _update_states(self):
        v = self.values()
        for key, ws in self.widgets.items():
            o = OPTIONS.get(key)
            active = True if o is None else _is_active(o, v)
            for w in ws:
                try:
                    w.state(["!disabled"] if active else ["disabled"])
                except tk.TclError:
                    pass

    # ---------- acciones de archivos ----------
    def _browse(self, key):
        o = OPTIONS[key]
        cur = self.vars[key].get().strip()
        start = cur if cur and Path(cur).exists() else str(APP_DIR)
        if o["kind"] == "dir":
            path = filedialog.askdirectory(initialdir=start, title=o["label"])
        else:
            path = filedialog.askopenfilename(initialdir=str(Path(start).parent if Path(start).is_file() else start),
                                              title=o["label"], filetypes=o["filetypes"] or [("Todos", "*.*")])
        if path:
            self.vars[key].set(path)

    def _save_config(self, path):
        try:
            Path(path).write_text(json.dumps(self.values(), indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _load_config(self, path, silent=False):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if not silent:
                messagebox.showerror("Configuración", "No se pudo leer ese archivo de configuración.")
            return
        for k, val in data.items():
            if k in self.vars:
                try:
                    self.vars[k].set(val)
                except tk.TclError:
                    pass
        self._update_states()
        self._update_mode_text()

    def _save_as(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Configuración", "*.json")],
                                         initialdir=str(APP_DIR), title="Guardar configuración")
        if p:
            self._save_config(p)

    def _load_from(self):
        p = filedialog.askopenfilename(filetypes=[("Configuración", "*.json")], initialdir=str(APP_DIR),
                                       title="Cargar configuración")
        if p:
            self._load_config(p)

    def _reset(self):
        if messagebox.askyesno("Restablecer", "¿Volver a los valores iniciales de todas las opciones?"):
            for k, val in initial_values(self.vars["source"].get()).items():
                if k in self.vars:
                    self.vars[k].set(val)
            self._update_states()
            self._update_mode_text()

    # ---------- ejecución ----------
    def _command(self):
        v = self.values()
        args, errors = build_args(v, v["mode"])
        return args, errors, v

    def _env(self, v):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        ff = str(v.get("ffmpeg_path", "")).strip()
        if ff:
            env["NTRAJ_FFMPEG"] = ff
        return env

    def _show_command(self):
        args, errors, v = self._command()
        if errors:
            messagebox.showwarning("Revisa estos datos", "\n\n".join(errors))
            return
        text = format_command([python_exe(), str(PIPELINE), *args])
        win = tk.Toplevel(self)
        win.title("Comando equivalente")
        win.geometry("820x260")
        ttk.Label(win, text="Este es el comando que ejecuta el botón (puedes copiarlo y usarlo en una terminal):",
                  wraplength=780).pack(anchor="w", padx=10, pady=8)
        t = tk.Text(win, wrap="word", height=8, font=("Consolas", 9))
        t.insert("1.0", text)
        t.pack(fill="both", expand=True, padx=10)

        def copy():
            self.clipboard_clear()
            self.clipboard_append(text)

        ttk.Button(win, text="Copiar", command=copy).pack(pady=8)

    def _run(self):
        if self.proc and self.proc.poll() is None:
            return
        args, errors, v = self._command()
        if errors:
            messagebox.showwarning("Revisa estos datos", "\n\n".join(errors))
            return
        if not PIPELINE.exists():
            messagebox.showerror("Falta run_pipeline.py", f"No encuentro {PIPELINE}.\nColoca gui.py en la misma carpeta que run_pipeline.py.")
            return
        self._save_config(CONFIG_FILE)
        cmd = [python_exe(), "-u", str(PIPELINE), *args]
        kw = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                  cwd=str(APP_DIR), env=self._env(v), bufsize=1)
        if os.name == "nt":
            kw["creationflags"] = CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True
        self._clear_log()
        self._append("Ejecutando:\n" + format_command(cmd) + "\n\n", "info")
        try:
            self.proc = subprocess.Popen(cmd, **kw)
        except OSError as e:
            messagebox.showerror("No se pudo iniciar", str(e))
            return
        self.stopped = False
        self.video_total = self.video_done = 0
        self.pb.configure(mode="indeterminate", value=0)
        self.pb.start(12)
        self.status.configure(text="Ejecutando…")
        self.btn_run.state(["disabled"])
        self.btn_stop.state(["!disabled"])
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc):
        for line in proc.stdout:
            self.q.put(line)
        proc.wait()
        self.q.put(("__done__", proc.returncode))

    def _stop(self):
        if self.proc and self.proc.poll() is None:
            self.stopped = True
            self._kill_tree()
            self._append("\nProceso detenido por el usuario.\n", "warn")

    def _kill_tree(self):
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True,
                               creationflags=CREATE_NO_WINDOW)
            else:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass

    def _poll(self):
        try:
            for _ in range(400):
                item = self.q.get_nowait()
                if isinstance(item, tuple) and item[0] == "__done__":
                    self._finished(item[1])
                else:
                    self._handle_line(item)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _handle_line(self, line):
        text = line.rstrip("\n")
        low = text.lower()
        if re.search(r"traceback|error|exception", low) and "errorbar" not in low:
            tag = "error"
        elif "aviso" in low or "warning" in low:
            tag = "warn"
        elif re.search(r"^\s*\[(\d/6|ventana|extra|tiempo)\]", text):
            tag = "stage"
        elif "guardado" in low or low.startswith("listo"):
            tag = "ok"
        else:
            tag = None
        self._append(text + "\n", tag)

        m = re.search(r"\[(\d)/6\]\s*(.*)", text)
        if m:
            self.status.configure(text=f"Etapa {m.group(1)} de 6: {m.group(2)[:90]}")
        m = re.search(r"\[tiempo\]\s*(.*)", text)
        if m:
            self.status.configure(text=f"Terminado: {m.group(1)[:110]}")
        m = re.search(r"\[ventana\]\s*(.*)", text)
        if m:
            self.status.configure(text=f"Preparando figuras — {m.group(1)[:100]}")
        m = re.search(r"Renderizando (\d+) video", text)
        if m:
            self.video_total, self.video_done = int(m.group(1)), 0
            self.pb.stop()
            self.pb.configure(mode="determinate", maximum=max(1, self.video_total), value=0)
            self.status.configure(text=f"Renderizando videos: 0 de {self.video_total}")
        if re.search(r"Guardado: .*\.mp4", text) and self.video_total:
            self.video_done += 1
            self.pb.configure(value=self.video_done)
            self.status.configure(text=f"Renderizando videos: {self.video_done} de {self.video_total}")

    def _finished(self, code):
        self.pb.stop()
        self.btn_run.state(["!disabled"])
        self.btn_stop.state(["disabled"])
        if self.stopped:
            self.status.configure(text="Detenido.")
        elif code == 0:
            self.pb.configure(mode="determinate", maximum=1, value=1)
            self.status.configure(text="Terminado correctamente. Usa «Abrir carpeta de resultados».")
            self._append("\n✔ Terminado correctamente.\n", "ok")
            self.bell()
            messagebox.showinfo("Terminado", "El proceso terminó correctamente.")
        else:
            self.pb.configure(mode="determinate", maximum=1, value=0)
            self.status.configure(text=f"Terminó con errores (código {code}). Revisa el registro en rojo.")
            self._append(f"\n✘ El proceso terminó con errores (código {code}).\n", "error")
            self.bell()

    # ---------- utilidades ----------
    def _append(self, text, tag=None):
        self.log.configure(state="normal")
        self.log.insert("end", text, tag or ())
        n = int(self.log.index("end-1c").split(".")[0])
        if n > 20000:
            self.log.delete("1.0", f"{n - 15000}.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _open_results(self):
        out = Path(str(self.vars["outdir"].get()).strip() or "resultados").expanduser()
        if not out.is_absolute():
            out = APP_DIR / out
        if not out.exists():
            messagebox.showinfo("Resultados", f"Todavía no existe la carpeta:\n{out}")
            return
        try:
            if os.name == "nt":
                os.startfile(str(out))  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(out)])
            else:
                subprocess.Popen(["xdg-open", str(out)])
        except Exception as e:
            messagebox.showerror("Resultados", str(e))

    def _check_install(self):
        self._append("\nRevisando la instalación…\n", "info")
        v = self.values()
        ff = str(v.get("ffmpeg_path", "")).strip()

        def work():
            out = []
            try:
                r = subprocess.run([python_exe(), "-c", CHECK_SCRIPT], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=120,
                                   creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
                out.append(r.stdout.strip())
            except Exception as e:
                out.append(f"No se pudo revisar Python: {e}")
            out.append("  OK      carpeta ntraj" if (APP_DIR / "ntraj").is_dir() else "  FALTA   carpeta ntraj (junto a gui.py)")
            out.append("  OK      run_pipeline.py" if PIPELINE.exists() else "  FALTA   run_pipeline.py (junto a gui.py)")
            exe = ff or shutil.which("ffmpeg") or ""
            if exe and (Path(exe).exists() or shutil.which(exe)):
                try:
                    r = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30,
                                       creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
                    out.append("  OK      ffmpeg: " + r.stdout.splitlines()[0][:70] + f"\n          ({exe})")
                except Exception as e:
                    out.append(f"  FALLA   ffmpeg en {exe}: {e}")
            else:
                out.append("  FALTA   ffmpeg (sin él no se generan videos). Indica su ruta en la pestaña 4, "
                           "o instálalo desde https://www.gyan.dev/ffmpeg/builds/")
            for line in out:
                for sub in line.splitlines():
                    self.q.put(sub + "\n")

        threading.Thread(target=work, daemon=True).start()

    def _howto(self):
        messagebox.showinfo("¿Cómo se usa?", (
            "1) Pestaña «1. Datos»: elige tu carpeta de Kilosort (y, si quieres, el archivo de eventos) o un CSV.\n\n"
            "2) Deja marcada la «Pasada 1» y pulsa Ejecutar. Se calcula la trayectoria y se genera el dendrograma "
            "(fig_family_dendrogram.png) en la carpeta de resultados.\n\n"
            "3) Mira el dendrograma, decide cuántas familias hay y escribe ese número en el cuadro «Número de "
            "familias» que está junto a la Pasada 2.\n\n"
            "4) Elige la «Pasada 2» y pulsa Ejecutar: se generan las familias, las gráficas y los videos.\n\n"
            "Consejos: para grabaciones largas sube «Salto entre cuadros» (pestaña 4) y usa varios «Videos en paralelo».\n"
            "El botón «Ver comando» te muestra el comando equivalente."))

    def _on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("Salir", "Hay un proceso en marcha. ¿Detenerlo y salir?"):
                return
            self.stopped = True
            self._kill_tree()
        self._save_config(CONFIG_FILE)
        self.destroy()


def main():
    try:  # pantallas de alta resolución en Windows: texto nítido
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()


if __name__ == "__main__":
    main()
