#!/usr/bin/env python3
"""
Pipeline completo: matriz binaria neuronas x tiempo -> PCA -> fase poblacional ->
coherencia -> estadística circular por neurona -> animación .mp4 de la trayectoria.

Réplica (en Python) del tratamiento de Bush et al. 2023 / cibrrig, usando como
referencia la actividad poblacional en vez de la respiración.

Uso:
    python run_pipeline.py --csv datos.csv --dt 0.001 --outdir resultados/

Ver `python run_pipeline.py --help` para todos los parámetros.
"""
from __future__ import annotations
import argparse
import json
import os
import time as _time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ntraj import io_utils, population, phase_coherence, animate, clustering, dimreduction, editing, parallel, polar, event_stats

_LAP = [_time.perf_counter()]


def _lap(label):
    """Imprime cuánto tardó la etapa que acaba de terminar (para ver dónde se va el tiempo)."""
    now = _time.perf_counter()
    print(f"      [tiempo] {label}: {now - _LAP[0]:.1f} s")
    _LAP[0] = now


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=None, help="CSV neuronas x tiempo (binario). Alternativa a --ks_dir.")
    p.add_argument("--dt", type=float, default=None, help="Paso temporal (s) entre columnas del CSV (obligatorio con --csv)")
    p.add_argument("--ks_dir", default=None,
                    help="Carpeta de Kilosort/Phy con spike_times.npy y spike_clusters.npy (alternativa a --csv). "
                         "Solo se usan las neuronas 'good', según cluster_KSLabel.tsv actualizado con cluster_group.tsv.")
    p.add_argument("--ks_fs", type=float, default=None,
                    help="Frecuencia de muestreo (Hz) de spike_times.npy, que viene en muestras. Si se omite, se lee "
                         "sample_rate de params.py en --ks_dir y, si no existe, se usan 30000.")
    p.add_argument("--ks_labels_tsv", default=None, help="Ruta alternativa a cluster_KSLabel.tsv")
    p.add_argument("--ks_group_tsv", default=None, help="Ruta alternativa a cluster_group.tsv")
    p.add_argument("--evt_file", default=None,
                    help="Archivo de eventos (p.ej. Fer257_g0_t0.nidq.evt.op1; primera columna = tiempo). Si se da, "
                         "la trayectoria y las familias se calculan UNA vez con todo el registro y los videos/gráficas "
                         "se entregan por evento, solo en la ventana [evento - win_before, evento + win_after].")
    p.add_argument("--evt_unit", choices=["ms", "s", "samples"], default="ms",
                    help="Unidad de la primera columna del archivo de eventos (default: ms)")
    p.add_argument("--win_before", type=float, default=100.0, help="Segundos ANTES de cada evento a mostrar [default 100]")
    p.add_argument("--win_after", type=float, default=100.0, help="Segundos DESPUÉS de cada evento a mostrar [default 100]")
    p.add_argument("--evt_index", type=int, nargs="+", default=None,
                    help="Procesar solo estos eventos (números desde 1, en el orden del archivo). Por defecto, todos.")
    p.add_argument("--neuron_id_col", action="store_true", help="La primera columna del CSV es el ID de neurona")
    p.add_argument("--outdir", default="ntraj_out", help="Carpeta de salida")

    # Paso 1: actividad poblacional
    p.add_argument("--pop_binsize", type=float, default=0.01, help="Tamaño de bin (s) para la señal poblacional [default 10ms]")
    p.add_argument("--pop_sigma", type=float, default=0.05, help="Sigma (s) del suavizado gaussiano poblacional [default 50ms]")

    # Respiración opcional (método original de Bush): si se da, reemplaza a la
    # actividad poblacional como señal de referencia para fase/coherencia/segmentación.
    p.add_argument("--resp_csv", default=None,
                    help="CSV opcional con UNA columna de respiración, para usarla como señal de "
                         "referencia (como en el método original de Bush et al.) en vez de la "
                         "actividad poblacional. Se realinea automáticamente a la base de tiempo "
                         "de los datos neuronales por interpolación.")
    p.add_argument("--resp_dt", type=float, default=None,
                    help="Duración (s) de cada fila del CSV de respiración (obligatorio si usas --resp_csv; "
                         "p.ej. 0.05 si tus datos de respiración vienen en columnas de 50ms)")
    p.add_argument("--resp_t0", type=float, default=0.0,
                    help="Tiempo (s) correspondiente a la primera fila del CSV de respiración")

    # Paso 2: PCA
    p.add_argument("--pca_binsize", type=float, default=0.005, help="Tamaño de bin (s) para el PCA [default 5ms, como cibrrig]")
    p.add_argument("--pca_sigma", type=float, default=0.01, help="Sigma (s) del suavizado para PCA [default 10ms, como cibrrig]")
    p.add_argument("--ndims", type=int, default=10, help="Número de componentes/dimensiones a calcular")
    p.add_argument("--pca_t0", type=float, default=None, help="Inicio (s) del intervalo de AJUSTE de la reducción de dimensionalidad (default: todo)")
    p.add_argument("--pca_tf", type=float, default=None, help="Fin (s) del intervalo de AJUSTE de la reducción de dimensionalidad (default: todo)")
    p.add_argument("--dimred_method", choices=["pca", "tsne", "umap", "isomap", "ltsa"], default="pca",
                    help="Método de reducción de dimensionalidad. 'pca' (default, igual que siempre). "
                         "'tsne'/'umap'/'isomap'/'ltsa' son alternativas no lineales (más lentas; ver README).")
    p.add_argument("--dimred_n_neighbors", type=int, default=15,
                    help="[umap/isomap/ltsa] tamaño de vecindad local usado por el método")
    p.add_argument("--dimred_perplexity", type=float, default=30,
                    help="[tsne] perplejidad (aprox. cuántos vecinos considera cada punto)")

    # Edición de actividad antes de calcular la trayectoria: aplana las ráfagas de
    # actividad alta a una línea constante, para ver el manifold de la actividad BAJA.
    # Reutiliza los mismos parámetros de detección de ráfagas que --segmentation burst
    # (--burst_threshold_frac, --burst_min_distance, --burst_min_duration,
    # --burst_min_peak_frac, --burst_min_peak_height), definidos más abajo.
    p.add_argument("--flatten_bursts", action="store_true",
                    help="Antes de calcular la trayectoria, reemplaza las ráfagas de actividad ALTA por "
                         "una línea constante (por neurona), para que la reducción de dimensionalidad "
                         "capture solo la estructura de la actividad BASAL/baja (su 'manifold'). No afecta "
                         "la fase, coherencia ni estadística por neurona, que siguen viendo la actividad real.")
    p.add_argument("--flatten_mode", choices=["baseline_median", "pre_burst", "zero"], default="baseline_median",
                    help="Cómo se rellena cada ráfaga aplanada: 'baseline_median' (default, cada neurona a su "
                         "propia mediana fuera de ráfagas — todas las ráfagas quedan en el mismo punto), "
                         "'pre_burst' (cada ráfaga al valor justo antes de empezar), o 'zero' (todo a cero).")

    # Paso 3: fase y coherencia
    p.add_argument("--no_phase", action="store_true",
                    help="Correr SIN fases: omite la fase de Hilbert, la coherencia espectral y la estadística "
                         "circular por neurona (y sus figuras/CSV). El video se colorea por tiempo en vez de por "
                         "fase, y --segmentation cycle (que depende de la fase) se cambia automáticamente a burst. "
                         "Las familias, la reducción de dimensionalidad y --flatten_bursts funcionan igual.")
    p.add_argument("--phase_band", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                    help="Banda (Hz) para el filtro pasa-banda antes de Hilbert. Si se omite, se auto-detecta la frecuencia dominante.")
    p.add_argument("--coh_nperseg", type=int, default=None, help="nperseg para scipy.signal.coherence")

    # Histogramas angulares de fase preferida (estilo Bush & Ramirez 2024, Fig. 1g)
    p.add_argument("--angular_hist", action="store_true",
                    help="Genera el HISTOGRAMA ANGULAR de fase preferida: ángulo = fase, radio = número de neuronas cuya "
                         "fase preferida cae en ese bin. Se genera con todos los ciclos y, si corres con --n_families, "
                         "también uno POR FAMILIA (cada neurona recalcula su fase preferida con los spikes de esa familia).")
    p.add_argument("--angular_phase", choices=["event", "hilbert"], default="event",
                    help="Fase usada. 'event' (default) = la del artículo: 0 al inicio de cada ráfaga/respiración, pi al final y "
                         "de -pi a 0 hasta la siguiente (las ráfagas se detectan en la señal de referencia con los parámetros "
                         "--burst_*). 'hilbert' = la fase de Hilbert (no con --no_phase; solo histograma global, sin familias).")
    p.add_argument("--angular_hist_bins", type=int, default=24, help="Bins angulares del histograma [default 24 = 15 grados]")
    p.add_argument("--angular_alpha", type=float, default=0.001,
                    help="Solo se cuentan neuronas 'fásicas': prueba de Rayleigh con p < este valor [default 0.001]")
    p.add_argument("--angular_min_L", type=float, default=0.1,
                    help="...y selectividad direccional L (0 a 1) de al menos este valor [default 0.1]")
    p.add_argument("--angular_pref", choices=["peak", "vector"], default="peak",
                    help="Qué es la 'fase preferida' de una neurona: 'peak' = fase del máximo de su curva de sintonía "
                         "(default); 'vector' = fase de su vector medio (más estable con pocos spikes).")
    p.add_argument("--event_stats", action="store_true",
                    help="Estadística de las familias ANTES y DESPUÉS de cada evento (requiere --evt_file y --n_families): "
                         "aparición de cada familia, cambios entre familias, recurrencia (que tras una familia vuelva la misma) "
                         "y matrices de transición. Guarda un Excel (estadistica_eventos.xlsx), CSV y dos gráficas.")
    p.add_argument("--evstats_bin", type=float, default=10.0,
                    help="Ancho (s) de los bins del perfil de aparición alrededor del evento [default 10]")
    p.add_argument("--angular_extras", action="store_true",
                    help="Además genera, para todos los ciclos, las curvas de sintonía polares de neuronas de ejemplo "
                         "(radio = tasa normalizada) y la teselación del ciclo por las neuronas fásicas.")

    # Paso 5: animación
    p.add_argument("--anim_dims", type=int, nargs="+", default=[0, 1, 2], help="Índices de PCs a animar (2 o 3 valores, 0-indexado)")
    p.add_argument("--anim_t0", type=float, default=None, help="Inicio (s) del segmento a animar")
    p.add_argument("--anim_tf", type=float, default=None, help="Fin (s) del segmento a animar")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--frame_step", type=float, default=0.02, help="Separación temporal (s) entre cuadros del video")
    p.add_argument("--trail_seconds", type=float, default=1.0)
    p.add_argument("--n_jobs", type=int, default=-1,
                    help="Hilos para las etapas paralelizables (suavizado del raster, coherencia por neurona, "
                         "Isomap/LTSA/t-SNE). -1 (default) = todos los núcleos. El resultado es idéntico al de 1 hilo.")
    p.add_argument("--workers", type=int, default=1,
                    help="Videos a renderizar EN PARALELO (un proceso por video). Default 1 (como antes). Con muchos "
                         "eventos es lo que más acelera: prueba con la mitad de tus núcleos (cada proceso usa ~0.5-1 GB de RAM).")
    p.add_argument("--umap_parallel", action="store_true",
                    help="Deja que UMAP use todos los núcleos. OJO: umap-learn no permite fijar la semilla en paralelo, "
                         "así que cada corrida dará una proyección distinta. Sin este flag, UMAP es reproducible (1 núcleo).")
    p.add_argument("--video_dpi", type=int, default=None,
                    help="Resolución (dpi) de los videos. Bajarla (p.ej. 100) acelera el render; por defecto 150 (video "
                         "principal) y 130 (videos de familias).")
    p.add_argument("--also_full_record", action="store_true",
                    help="En modo --evt_file, genera ADEMÁS las salidas del tramo completo analizado en la carpeta raíz "
                         "(figuras en el tiempo y videos de todo el registro), además de las de cada ventana.")
    p.add_argument("--history_seconds", type=float, default=15.0,
                    help="Cuánto historial tenue de trayectoria queda visible detrás de la cola opaca "
                         "(ventana deslizante, en segundos). Limitarlo evita que el video se vuelva "
                         "progresivamente más lento de generar en grabaciones largas.")
    p.add_argument("--no_rotate", action="store_true", help="No rotar la cámara 3D durante la animación")
    p.add_argument("--skip_animation", action="store_true", help="Correr solo el análisis (sin generar el .mp4)")

    # Paso 6: familias de curvas (agrupamiento jerárquico de ciclos por forma)
    p.add_argument("--skip_families", action="store_true", help="No calcular las familias de curvas (paso extra)")
    p.add_argument("--n_families", type=int, default=None,
                    help="Número de familias a cortar del dendrograma. Si se omite, SOLO se genera "
                         "el dendrograma (fig_family_dendrogram.png) para que decidas cuántas familias "
                         "hay; vuelve a correr con --n_families N para obtener las salidas completas.")
    p.add_argument("--segmentation", choices=["cycle", "burst"], default="cycle",
                    help="'cycle' (default): usa el ciclo COMPLETO entre reinicios de fase (incluye el "
                         "valle basal). 'burst': recorta SOLO la subida y bajada de cada ráfaga de "
                         "actividad poblacional (excluye el valle basal), y normaliza su duración "
                         "para comparar formas de igual longitud visual.")
    p.add_argument("--burst_threshold_frac", type=float, default=0.5,
                    help="[solo --segmentation burst] 0-1: a qué fracción de la altura del pico "
                         "(sobre el basal) se considera el inicio/fin de la ráfaga. 0.5=media altura.")
    p.add_argument("--burst_min_distance", type=float, default=0.3,
                    help="[solo --segmentation burst] distancia mínima (s) entre picos de ráfagas distintas.")
    p.add_argument("--burst_min_duration", type=float, default=0.05,
                    help="[solo --segmentation burst] descarta ráfagas más cortas que esto (s).")
    p.add_argument("--burst_min_peak_frac", type=float, default=0.3,
                    help="[solo --segmentation burst] descarta ráfagas cuyo pico sea menor a esta fracción "
                         "(0-1) del pico MÁS ALTO de toda la grabación. Evita que rebotes de ruido pequeños "
                         "(mucho más bajos que tus ráfagas reales) se cuelen como 'familias'. Default 0.3 "
                         "(30%% del pico máximo). Pon 0 para desactivar este filtro.")
    p.add_argument("--burst_min_peak_height", type=float, default=None,
                    help="[solo --segmentation burst] alternativa a --burst_min_peak_frac: umbral ABSOLUTO "
                         "de altura de pico (mismas unidades que tu señal de referencia), en vez de relativo "
                         "al pico máximo. Si das ambos, se usa el más estricto de los dos.")
    p.add_argument("--family_normalize_scale", action="store_true",
                    help="Además de centrar cada ciclo, normaliza su amplitud antes de comparar forma "
                         "(útil si crees que familias de igual forma pero distinto tamaño se están "
                         "separando solo por amplitud)")
    p.add_argument("--family_resample_points", type=int, default=50, help="Puntos de re-muestreo por ciclo para comparar formas")
    p.add_argument("--family_min_cycle_len", type=int, default=5, help="Mínimo de muestras para considerar válido un ciclo")
    p.add_argument("--family_min_arclength", type=float, default=None,
                    help="Longitud de arco mínima (mismas unidades que la proyección) para que un ciclo/ráfaga "
                         "se incluya en el agrupamiento. Si se omite, se calcula automáticamente (ver "
                         "--family_min_arclength_frac). Evita que ciclos casi-un-punto formen su propia familia espuria.")
    p.add_argument("--family_min_arclength_frac", type=float, default=0.25,
                    help="Si --family_min_arclength se omite, el umbral se calcula como esta fracción de la "
                         "mediana de longitudes de arco de todos los ciclos detectados. Default 0.25 (25%%).")
    p.add_argument("--family_pair_size", type=int, default=2,
                    help="Cuántas familias mostrar juntas por video (paneles más grandes con menos familias "
                         "por video). Default 2 (videos en pares). Con 1 genera un video por familia; con un "
                         "número >= n_families genera un solo video combinado, como antes.")

    return p


def _time_slice(tbins, t0, tf):
    """slice de `tbins` entre t0 y tf (None = todo)."""
    if t0 is None:
        return slice(None)
    s0, sf = np.searchsorted(tbins, [t0, tf])
    return slice(int(s0), int(sf))


def main():
    args = build_argparser().parse_args()
    if bool(args.csv) == bool(args.ks_dir):
        raise SystemExit("Error: indica exactamente UNA fuente de datos: --csv (matriz neuronas x tiempo) "
                         "o --ks_dir (carpeta de Kilosort).")
    if args.csv and args.dt is None:
        raise SystemExit("Error: con --csv debes indicar también --dt (duración en segundos de cada columna).")
    if args.resp_csv and args.resp_dt is None:
        raise SystemExit("Error: si usas --resp_csv debes indicar también --resp_dt (duración en segundos de cada fila del CSV de respiración).")

    if args.no_phase and args.segmentation == "cycle":
        print("Aviso: --no_phase está activo y --segmentation cycle depende de la fase; "
              "se usa --segmentation burst en su lugar.")
        args.segmentation = "burst"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    nj = parallel.resolve_n_jobs(args.n_jobs)
    print(f"Recursos: {os.cpu_count()} núcleos lógicos | hilos de cálculo (--n_jobs)={nj} | videos en paralelo (--workers)={max(1, args.workers)}")
    _LAP[0] = _time.perf_counter()

    fs_ks = None
    cluster_ids_orig = None
    if args.csv:
        print("[1/6] Cargando matriz binaria neuronas x tiempo...")
        matrix, time, neuron_ids = io_utils.load_binary_matrix(args.csv, dt=args.dt, neuron_id_col=args.neuron_id_col)
        print(f"      {matrix.shape[0]} neuronas x {matrix.shape[1]} bins ({time[-1]:.2f} s totales, dt original={args.dt}s)")
        spike_times, spike_clusters = io_utils.matrix_to_spike_times(matrix, time)
        del matrix
        print(f"      {spike_times.size} spikes totales reconstruidos")
        data_t0, data_t1 = float(time[0]), float(time[-1])
    else:
        print("[1/6] Cargando spikes de Kilosort (solo neuronas 'good')...")
        spike_times, spike_clusters, cluster_ids_orig, ks_info = io_utils.load_kilosort_good_spikes(
            args.ks_dir, fs=args.ks_fs, labels_tsv=args.ks_labels_tsv, group_tsv=args.ks_group_tsv)
        fs_ks = ks_info["fs"]
        print(f"      Frecuencia de muestreo: {fs_ks:.0f} Hz ({ks_info['fs_source']})")
        print(f"      {ks_info['n_clusters_present']} clusters con spikes; {ks_info['n_good']} son 'good' "
              f"({ks_info['n_labels_updated']} etiquetas actualizadas por cluster_group.tsv; "
              f"{ks_info['n_unlabeled']} clusters sin etiqueta, descartados)")
        print(f"      {ks_info['n_spikes_good']} de {ks_info['n_spikes_total']} spikes pertenecen a neuronas 'good'")
        if spike_times.size == 0:
            raise SystemExit("Error: no quedó ningún spike de neuronas 'good'. Revisa los archivos .tsv.")
        data_t0, data_t1 = 0.0, float(spike_times.max())
        print(f"      Registro: {data_t1:.1f} s")

    # ---- Eventos y ventanas de salida ----
    event_mode = bool(args.evt_file)
    rkw = {}
    if event_mode:
        if args.evt_unit == "samples" and not (fs_ks or args.ks_fs):
            raise SystemExit("Error: --evt_unit samples requiere --ks_fs (o usar --ks_dir).")
        events_s = io_utils.load_events(args.evt_file, unit=args.evt_unit, fs=fs_ks or args.ks_fs)
        print(f"      {len(events_s)} eventos leídos (unidad: {args.evt_unit}); primeros, en segundos: "
              + ", ".join(f"{e:.1f}" for e in events_s[:5]) + (" ..." if len(events_s) > 5 else ""))
        wins, skipped = io_utils.make_event_windows(events_s, args.win_before, args.win_after, data_t0, data_t1,
                                                    select=args.evt_index)
        if skipped:
            print(f"      Aviso: eventos fuera del registro [{data_t0:.1f}, {data_t1:.1f}] s, omitidos: {skipped}. "
                  f"Revisa --evt_unit si esperabas que estuvieran dentro.")
        if not wins:
            raise SystemExit("Error: ningún evento cae dentro del registro. Revisa --evt_unit y la sincronía de tiempos.")
        windows = []
        for w in wins:
            w["outdir"] = outdir / f"evento_{w['idx']:02d}_t{int(round(w['t_event']))}s"
            w["label"] = f"evento {w['idx']} (t={w['t_event']:.1f} s)"
            windows.append(w)
        if args.also_full_record:
            windows.append(dict(idx=None, t_event=None, t0=None, tf=None, outdir=outdir,
                                label="registro completo (todo el tramo analizado)"))
        span_lo, span_hi = min(w["t0"] for w in windows if w["t0"] is not None), max(w["tf"] for w in windows if w["tf"] is not None)
        sel = (spike_times >= span_lo) & (spike_times <= span_hi)
        spike_times, spike_clusters = spike_times[sel], spike_clusters[sel]
        rkw = dict(t_start=span_lo, t_stop=span_hi)
        print(f"      {len(windows)} ventana(s) de [-{args.win_before:.0f}, +{args.win_after:.0f}] s. Se analiza UNA vez el tramo "
              f"{span_lo:.1f}-{span_hi:.1f} s ({spike_times.size} spikes) y cada evento recorta su ventana.")
        if args.anim_t0 is not None or args.anim_tf is not None:
            print("      Nota: --anim_t0/--anim_tf se ignoran en modo eventos (las ventanas definen el recorte; solo aplican a la salida --also_full_record).")
        pd.DataFrame([dict(evento=w["idx"], t_evento_s=w["t_event"], t_inicio_s=w["t0"], t_fin_s=w["tf"],
                           carpeta=w["outdir"].name) for w in windows if w["t0"] is not None]).to_csv(outdir / "eventos_ventanas.csv", index=False)
    else:
        windows = [dict(idx=None, t_event=None, t0=None, tf=None, outdir=outdir, label="registro completo")]

    # ---- Paso 1: señal de referencia (actividad poblacional, o respiración si se dio --resp_csv) ----
    print("[2/6] Construyendo la señal de referencia...")
    pop_raster, pop_tbins, _ = population.rasterize(spike_times, spike_clusters, binsize=args.pop_binsize, **rkw)
    pop_rate = population.population_rate(pop_raster, sigma_s=args.pop_sigma, binsize_s=args.pop_binsize, mode="sum")
    del pop_raster  # liberar memoria: ya no se necesita
    fs_pop = 1.0 / args.pop_binsize

    if args.resp_csv:
        print(f"      Usando RESPIRACIÓN como referencia (método original de Bush): {args.resp_csv}")
        resp_raw, resp_time = io_utils.load_respiration(args.resp_csv, dt=args.resp_dt, t0=args.resp_t0)
        print(f"      {len(resp_raw)} muestras de respiración a {args.resp_dt*1000:.0f}ms, "
              f"realineadas por interpolación a {args.pop_binsize*1000:.0f}ms")
        reference_signal = io_utils.resample_to_grid(resp_raw, resp_time, pop_tbins)
        reference_label = "Respiración\n(referencia)"
    else:
        print("      Usando ACTIVIDAD POBLACIONAL como referencia (adaptación de este pipeline)")
        reference_signal = pop_rate
        reference_label = "Actividad\npoblacional (a.u.)"
    _lap("carga de datos y señal de referencia")

    # ---- Paso 2: reducción de dimensionalidad ----
    print(f"[3/6] Calculando reducción de dimensionalidad (método: {args.dimred_method})...")
    pca_prep = population.preprocess_pca(spike_times, spike_clusters, binsize=args.pca_binsize, sigma=args.pca_sigma, n_jobs=nj, **rkw)
    _lap("raster, suavizado y escalado")

    raster_for_trajectory = pca_prep["raster_scaled"]
    flatten_data = None
    if args.flatten_bursts:
        print("      --flatten_bursts activo: aplanando las ráfagas de actividad ALTA antes de calcular "
              "la trayectoria, para ver el manifold de la actividad BASAL/baja...")
        # Las ráfagas a aplanar siempre se detectan sobre la actividad poblacional REAL
        # (pop_rate), nunca sobre la respiración, aunque esta se esté usando como
        # referencia de fase — lo que se quiere aplanar son los picos de disparo neuronal.
        bursts_to_flatten = clustering.detect_bursts(
            pop_rate, pop_tbins,
            threshold_frac=args.burst_threshold_frac,
            min_distance_s=args.burst_min_distance,
            min_duration_s=args.burst_min_duration,
            min_peak_frac_of_max=args.burst_min_peak_frac,
            min_peak_height=args.burst_min_peak_height,
        )
        raster_for_trajectory, flat_mask = editing.flatten_high_activity(
            pca_prep["raster_scaled"], pca_prep["tbins"], bursts_to_flatten, mode=args.flatten_mode
        )
        frac_flat = 100.0 * flat_mask.mean() if len(flat_mask) else 0.0
        print(f"      {len(bursts_to_flatten)} ráfagas aplanadas ({frac_flat:.1f}% del tiempo total "
              f"reemplazado por una línea constante, modo='{args.flatten_mode}')")
        print("      Nota: la fase, la coherencia y la estadística por neurona se calculan igual, "
              "sobre la actividad REAL sin editar — solo la trayectoria usa la versión aplanada.")

        flatten_data = dict(orig=pca_prep["raster_scaled"].sum(axis=0), edit=raster_for_trajectory.sum(axis=0), mask=flat_mask)

    projection, dimred_model, dimred_info = dimreduction.reduce_dimensionality(
        raster_for_trajectory, pca_prep["tbins"], method=args.dimred_method, ndims=args.ndims,
        t0=args.pca_t0, tf=args.pca_tf, n_neighbors=args.dimred_n_neighbors, perplexity=args.dimred_perplexity,
        n_jobs=nj, umap_parallel=args.umap_parallel,
    )
    raster_for_trajectory = None
    pca_prep.pop("raster_scaled", None)  # liberar memoria (la proyección ya está calculada)
    _lap(f"reducción de dimensionalidad ({args.dimred_method})")
    var_explained = dimred_info.get("explained_variance_ratio")
    if var_explained is not None:
        print(f"      Varianza explicada (primeras {min(5, args.ndims)} PCs): "
              + ", ".join(f"PC{i+1}={v*100:.1f}%" for i, v in enumerate(var_explained[:5])))
    else:
        print(f"      (el método '{args.dimred_method}' no reporta varianza explicada por dimensión)")

    # ---- Paso 3: fase (Hilbert) y coherencia ----
    if args.no_phase:
        print("[4/6] --no_phase: se omiten la fase de Hilbert, la coherencia y la estadística circular.")
        print("[5/6] (omitido)")
        phase_pop = freqs = coh_matrix = stats_df = phase_on_pca_t = None
        # Sin fase, el video se colorea por tiempo (rampa de -pi a pi sobre el colormap viridis)
        video_color = np.linspace(-np.pi, np.pi, len(pca_prep["tbins"]))
        video_cmap = "viridis"
    else:
        print("[4/6] Calculando fase de Hilbert y coherencia espectral...")
        phase_pop, analytic_pop, band_used = phase_coherence.instantaneous_phase(reference_signal, fs=fs_pop, bandpass=tuple(args.phase_band) if args.phase_band else None)
        print(f"      Banda usada para la fase: {band_used[0]:.3f}-{band_used[1]:.3f} Hz")

        # Remuestrear la fase a la base de tiempo del PCA para poder colorear la trayectoria
        phase_cos_on_pca_t = np.interp(pca_prep["tbins"], pop_tbins, np.cos(phase_pop))
        phase_sin_on_pca_t = np.interp(pca_prep["tbins"], pop_tbins, np.sin(phase_pop))
        phase_on_pca_t = np.arctan2(phase_sin_on_pca_t, phase_cos_on_pca_t)

        # Coherencia de cada neurona vs la señal de referencia (a resolución del PCA).
        # Si la referencia es la actividad poblacional, se recalcula directo a esa resolución
        # (más preciso que interpolar); si es respiración, se interpola (no hay "raster" del que recalcularla).
        if args.resp_csv:
            reference_pca_t = io_utils.resample_to_grid(reference_signal, pop_tbins, pca_prep["tbins"])
        else:
            reference_pca_t = population.population_rate(pca_prep["raster"], sigma_s=args.pop_sigma, binsize_s=args.pca_binsize, mode="sum")
        freqs, coh_matrix, band_coh = phase_coherence.population_coherence(
            pca_prep["raster_smoothed"], reference_pca_t, fs=1.0 / args.pca_binsize, band=band_used, nperseg=args.coh_nperseg, n_jobs=nj
        )

        # ---- Paso 4: asignación de fase por spike + estadística circular ----
        print("[5/6] Asignando fase a cada spike y calculando estadística circular por neurona...")
        stats_df = phase_coherence.per_neuron_phase_stats(spike_times, spike_clusters, phase_pop, pop_tbins, cluster_ids=pca_prep["cbins"])
        stats_df["band_coherence"] = band_coh
        if cluster_ids_orig is not None:  # modo Kilosort: usar el id ORIGINAL del cluster
            stats_df.index = pd.Index(cluster_ids_orig[stats_df.index.values.astype(int)], name="cluster_id")
        stats_df.to_csv(outdir / "phase_coherence_stats.csv")
        print(f"      Guardado: {outdir / 'phase_coherence_stats.csv'}")


        video_color = phase_on_pca_t
        video_cmap = "twilight"

    pca_prep.pop("raster", None)           # liberar memoria: ya no se necesitan
    pca_prep.pop("raster_smoothed", None)
    _lap("fase, coherencia y estadística circular")

    # ---- Salidas globales (no dependen del tiempo): carpeta raíz ----
    _plot_static_summaries(outdir, freqs, coh_matrix, stats_df, var_explained)

    # Guardar arrays intermedios por si se quieren re-usar (p.ej. para regenerar el video con otros parámetros)
    np.savez(
        outdir / "pipeline_arrays.npz",
        projection=projection,
        pca_tbins=pca_prep["tbins"],
        phase_on_pca_t=phase_on_pca_t if phase_on_pca_t is not None else np.array([]),
        pop_rate=reference_signal,
        pop_tbins=pop_tbins,
        var_explained=var_explained if var_explained is not None else np.array([]),
    )

    pca_t = pca_prep["tbins"]
    # Límites de ejes GLOBALES: así todas las ventanas/eventos usan los mismos ejes y son comparables
    lim_proj = float(np.nanmax(np.abs(projection[:, args.anim_dims])) * 1.05)
    lims_proj = [-lim_proj, lim_proj]

    # ---- Paso 6 (global): familias de curvas (agrupamiento jerárquico de ciclos/ráfagas por forma) ----
    fam = None      # resultados de familias (None si no hay agrupamiento)
    shape = None    # longitud de arco / área de cada segmento (si hay segmentos)
    if not args.skip_families:
        if args.segmentation == "cycle":
            print("[extra] Detectando ciclos completos (fase a fase) y construyendo el árbol jerárquico...")
            cycles = clustering.segment_cycles(phase_on_pca_t, pca_t, min_len=args.family_min_cycle_len)
            resample_method = "arclength"
        else:
            print("[extra] Detectando ráfagas (subida-bajada) y construyendo el árbol jerárquico...")
            bursts_t = clustering.detect_bursts(
                reference_signal, pop_tbins,
                threshold_frac=args.burst_threshold_frac,
                min_distance_s=args.burst_min_distance,
                min_duration_s=args.burst_min_duration,
                min_peak_frac_of_max=args.burst_min_peak_frac,
                min_peak_height=args.burst_min_peak_height,
            )
            cycles = clustering.map_segments_to_index(bursts_t, pca_t)
            resample_method = "time"
        print(f"        {len(cycles)} segmentos detectados")

        # ---- Filtro de longitud de arco mínima (descarta ciclos "casi un punto") ----
        cycles_all = cycles  # lista completa, antes del filtro (para la figura de longitud de arco / área)
        if len(cycles) > 0:
            arclengths = clustering.compute_arclengths(projection, cycles, dims=args.anim_dims)
            cycles, arc_mask, arc_threshold_used = clustering.filter_short_cycles(
                cycles, arclengths, min_arclength=args.family_min_arclength, min_arclength_frac=args.family_min_arclength_frac
            )
            n_dropped = int(np.sum(~arc_mask))
            print(f"        Filtro de longitud de arco mínima (umbral={arc_threshold_used:.4f}): "
                  f"{n_dropped} de {len(arc_mask)} segmentos descartados por ser casi un punto")

            step = np.diff(projection[:, args.anim_dims], axis=0)
            shape = dict(
                seg_times=np.array([(c["t_start"] + c["t_end"]) / 2 for c in cycles_all]),
                arclengths=arclengths, areas=clustering.compute_loop_areas(projection, cycles_all, dims=args.anim_dims),
                kept=arc_mask, threshold=arc_threshold_used,
                cum_arclength=np.concatenate([[0.0], np.cumsum(np.sqrt((step ** 2).sum(axis=1)))]),
                labels_full=None,
            )

        if len(cycles) < 3:
            print("        Muy pocos segmentos detectados como para agrupar en familias; se omite este paso.")
        else:
            resampled = clustering.resample_cycles(
                projection, cycles, dims=args.anim_dims, n_points=args.family_resample_points, method=resample_method
            )
            Z, X_flat = clustering.build_linkage(resampled, normalize_scale=args.family_normalize_scale)

            animate.plot_dendrogram(Z, fn_out=outdir / "fig_family_dendrogram.png")
            print(f"        Guardado: {outdir / 'fig_family_dendrogram.png'}")

            fam = dict(cycles=cycles, resampled=resampled, labels=None, n_families=None, time_labels_pop=None,
                       # En modo 'burst' se dibuja la versión normalizada en duración (resampled);
                       # en modo 'cycle' se mantiene el segmento crudo.
                       draw_resampled=resampled if args.segmentation == "burst" else None,
                       lim_res=float(np.nanmax(np.abs(resampled)) * 1.05))

            if args.n_families is None:
                print("        No especificaste --n_families: revisa el dendrograma y vuelve a correr")
                print("        agregando, por ejemplo, --n_families 5 para generar las familias completas.")
            else:
                labels = clustering.labels_from_linkage(Z, args.n_families)
                labels = clustering.renumber_families_by_appearance(cycles, labels)
                n_families = args.n_families
                print(f"        Cortado en {n_families} familias (numeradas por orden de aparición en el tiempo)")

                # ---- Calidad del agrupamiento: Silhouette + Davies-Bouldin ----
                quality = clustering.evaluate_clustering(X_flat, labels)
                print(f"        Calidad del agrupamiento -> Silhouette: {quality['silhouette']:.3f} "
                      f"(más alto = mejor, rango -1 a 1)  |  "
                      f"Davies-Bouldin: {quality['davies_bouldin']:.3f} (más bajo = mejor)")
                with open(outdir / "family_cluster_quality.txt", "w", encoding="utf-8") as f:
                    f.write(f"n_families: {quality['n_families']}\n")
                    f.write(f"silhouette_score: {quality['silhouette']:.4f}  (rango -1 a 1, MAS ALTO = mejor separación)\n")
                    f.write(f"davies_bouldin_score: {quality['davies_bouldin']:.4f}  (rango >=0, MAS BAJO = mejor separación)\n")
                print(f"        Guardado: {outdir / 'family_cluster_quality.txt'}")

                rows = []
                for i_c, (c, lab) in enumerate(zip(cycles, labels)):
                    row = dict(cycle_id=i_c, t_start=c["t_start"], t_end=c["t_end"],
                               duration=c["t_end"] - c["t_start"], family=int(lab) + 1)
                    if event_mode:
                        mid = (c["t_start"] + c["t_end"]) / 2
                        row["eventos"] = ";".join(str(w["idx"]) for w in windows if w["t0"] is not None and w["t0"] <= mid <= w["tf"])
                    rows.append(row)
                pd.DataFrame(rows).to_csv(outdir / "family_labels.csv", index=False)
                print(f"        Guardado: {outdir / 'family_labels.csv'}")

                fam.update(labels=labels, n_families=n_families,
                           time_labels_pop=clustering.label_time_axis(pop_tbins, cycles, labels))
                if shape is not None:
                    shape["labels_full"] = np.full(len(cycles_all), -1, dtype=int)
                    shape["labels_full"][shape["kept"]] = labels

                if event_mode:  # resumen GLOBAL (todos los eventos juntos); por evento va en cada carpeta
                    means_g = clustering.mean_trajectory_per_family(resampled, labels, n_families)
                    animate.plot_family_mean_trajectories(
                        resampled, labels, n_families, means_g,
                        fn_out=outdir / "fig_family_mean_trajectories.png", dims=args.anim_dims,
                        lims=[-fam["lim_res"], fam["lim_res"]])
                    print(f"        Guardado (global): {outdir / 'fig_family_mean_trajectories.png'}")
    else:
        print("[extra] Familias omitidas (--skip_families)")

    _lap("familias de curvas")

    if args.angular_hist:
        _run_angular(args, outdir, spike_times, spike_clusters, cluster_ids_orig, reference_signal, pop_tbins,
                     phase_pop, fam if (fam is not None and fam.get("labels") is not None) else None)
        _lap("histogramas angulares de fase preferida")

    if args.event_stats:
        _run_event_stats(args, outdir, windows, fam if (fam is not None and fam.get("labels") is not None) else None)
        _lap("estadística de familias por evento")

    # ---- Salidas por ventana (o del registro completo si no hay --evt_file) ----
    video_jobs = []
    has_labels = fam is not None and fam["labels"] is not None
    pair_size = max(1, args.family_pair_size)
    pairs = [list(range(i, min(i + pair_size, fam["n_families"]))) for i in range(0, fam["n_families"], pair_size)] if has_labels else []

    for win in windows:
        wdir = win["outdir"]
        wdir.mkdir(parents=True, exist_ok=True)
        t0, tf = win["t0"], win["tf"]
        if t0 is not None:
            print(f"[ventana] {win['label']}: {t0:.1f}-{tf:.1f} s  ->  {wdir.name}/")
        elif event_mode:
            print(f"[ventana] {win['label']}  ->  carpeta raíz")
        sl_pop, sl_pca = _time_slice(pop_tbins, t0, tf), _time_slice(pca_t, t0, tf)
        in_win = (lambda c: True) if t0 is None else (lambda c: c["t_start"] >= t0 and c["t_end"] <= tf)

        # (1) señal de referencia + fase (coloreada por familia si ya hay familias)
        phase_w = None if phase_pop is None else phase_pop[sl_pop]
        if has_labels:
            animate.plot_signal_and_phase_colored_by_family(
                pop_tbins[sl_pop], reference_signal[sl_pop], phase_w, fam["time_labels_pop"][sl_pop], fam["n_families"],
                fn_out=wdir / "fig_population_rate_and_phase.png", signal_label=reference_label.replace("\n", " "))
        else:
            _plot_reference_and_phase(wdir / "fig_population_rate_and_phase.png", pop_tbins[sl_pop],
                                      reference_signal[sl_pop], phase_w, reference_label)

        # (2) vista previa 3D de la trayectoria
        _plot_projection_preview(wdir / "fig_trajectory_preview_3d.png", projection[sl_pca], lims_proj)

        # (3) comparación antes/después de aplanar ráfagas
        if flatten_data is not None:
            if t0 is not None:
                animate.plot_flatten_comparison(pca_t, flatten_data["orig"], flatten_data["edit"], flatten_data["mask"],
                                                fn_out=wdir / "fig_flatten_before_after.png", t0=t0, tf=tf)
            else:
                animate.plot_flatten_comparison(pca_t, flatten_data["orig"], flatten_data["edit"], flatten_data["mask"],
                                                fn_out=wdir / "fig_flatten_before_after.png")
                zoom_dur = min(20.0, pca_t[-1] - pca_t[0])
                animate.plot_flatten_comparison(pca_t, flatten_data["orig"], flatten_data["edit"], flatten_data["mask"],
                                                fn_out=wdir / "fig_flatten_before_after_zoom.png",
                                                t0=pca_t[0], tf=pca_t[0] + zoom_dur)

        # (4) longitud de arco y área en el tiempo
        if shape is not None:
            sel = np.ones(len(shape["seg_times"]), dtype=bool) if t0 is None else (shape["seg_times"] >= t0) & (shape["seg_times"] <= tf)
            if sel.any():
                cum_w = shape["cum_arclength"][sl_pca]
                lf = shape["labels_full"]
                animate.plot_shape_metrics_over_time(
                    shape["seg_times"][sel], shape["arclengths"][sel], shape["areas"][sel], shape["kept"][sel],
                    fn_out=wdir / "fig_arclength_area_over_time.png",
                    labels_kept=None if lf is None else lf[sel][shape["kept"][sel]],
                    n_families=fam["n_families"] if has_labels else None, arclen_threshold=shape["threshold"],
                    cum_t=pca_t[sl_pca], cum_arclength=cum_w - cum_w[0])

        # (5) figuras de familias de la ventana
        if has_labels:
            idx_w = [i_c for i_c, c in enumerate(fam["cycles"]) if in_win(c)]
            if idx_w:
                cyc_w = [fam["cycles"][i_c] for i_c in idx_w]
                lab_w = fam["labels"][idx_w]
                res_w = fam["resampled"][idx_w]
                animate.plot_family_overview(
                    projection, cyc_w, lab_w, fam["n_families"], fn_out=wdir / "fig_family_trajectories.png",
                    dims=args.anim_dims, resampled=res_w if fam["draw_resampled"] is not None else None, lims=lims_proj)
                means_w = clustering.mean_trajectory_per_family(res_w, lab_w, fam["n_families"])
                animate.plot_family_mean_trajectories(
                    res_w, lab_w, fam["n_families"], means_w, fn_out=wdir / "fig_family_mean_trajectories.png",
                    dims=args.anim_dims, lims=[-fam["lim_res"], fam["lim_res"]])

        # (6) videos: se encolan y se renderizan al final (en paralelo si --workers > 1)
        if args.skip_animation:
            continue
        v_t0, v_tf = (args.anim_t0, args.anim_tf) if t0 is None else (t0, tf)
        a_lo = pca_t[0] if v_t0 is None else v_t0
        a_hi = pca_t[-1] if v_tf is None else v_tf
        n_frames_est = int((a_hi - a_lo) / args.frame_step)
        print(f"      Video en cola: {wdir.name}/ ({a_hi - a_lo:.1f}s de datos, ~{n_frames_est} cuadros con frame_step={args.frame_step}s)")
        if n_frames_est > 3000:
            print(f"      Aviso: son muchos cuadros ({n_frames_est}); puede tardar bastante. Si quieres que sea más rápido, "
                  f"aumenta --frame_step (p.ej. 0.05 o 0.1), baja --video_dpi o usa --workers.")
        video_jobs.append(dict(kind="main", fn_out=wdir / "trajectory_animation.mp4", t0=v_t0, tf=v_tf))
        if has_labels:
            for pair in pairs:
                pair_label = "-".join(str(f + 1) for f in pair)
                video_jobs.append(dict(kind="families", fn_out=wdir / f"trajectory_animation_families_fam{pair_label}.mp4",
                                       t0=v_t0, tf=v_tf, pair=pair))

    _lap("figuras de las ventanas")

    # ---- Videos (en paralelo si --workers > 1) ----
    if video_jobs:
        common = dict(fps=args.fps, frame_step=args.frame_step, trail_seconds=args.trail_seconds,
                      history_seconds=args.history_seconds, rotate=not args.no_rotate, lims=lims_proj)
        if args.video_dpi:
            common["dpi"] = args.video_dpi
        ctx = dict(projection=projection, pca_t=pca_t, video_color=video_color, video_cmap=video_cmap,
                   show_phase=not args.no_phase, dims=args.anim_dims, common=common,
                   cycles=fam["cycles"] if has_labels else None, labels=fam["labels"] if has_labels else None,
                   n_families=fam["n_families"] if has_labels else None,
                   draw_resampled=fam["draw_resampled"] if has_labels else None)
        n_workers = min(max(1, args.workers), len(video_jobs))
        print(f"[6/6] Renderizando {len(video_jobs)} video(s) con {n_workers} proceso(s) en paralelo...")
        if n_workers == 1:
            _init_video_worker(ctx)
            for job in video_jobs:
                _run_video_job(job)
                print(f"      Guardado: {job['fn_out']}")
        else:
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[var] = "1"  # que cada proceso use 1 hilo de BLAS y no se pisen entre sí
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_video_worker, initargs=(ctx,)) as ex:
                futs = {ex.submit(_run_video_job, job): job for job in video_jobs}
                for fu in as_completed(futs):
                    fu.result()
                    print(f"      Guardado: {futs[fu]['fn_out']}")
        _lap("videos")

    if stats_df is not None:
        print("\nListo. Resumen de estadística circular (primeras 5 neuronas):")
        print(stats_df.head())
    else:
        print("\nListo (corrida sin fases: no se generó estadística circular por neurona).")


def _run_event_stats(args, outdir, windows, fam):
    """Estadística de las familias antes/después de cada evento: aparición, cambios, recurrencia y transiciones."""
    wins = [w for w in windows if w["t0"] is not None]
    if not wins:
        print("[eventos] La estadística por evento necesita un archivo de eventos (--evt_file); se omite.")
        return
    if fam is None:
        print("[eventos] La estadística por evento necesita las familias (Pasada 2: --n_families); se omite.")
        return
    seg = fam["cycles"]
    mid = np.array([(c["t_start"] + c["t_end"]) / 2 for c in seg])
    stats = event_stats.compute_event_statistics(mid, np.asarray(fam["labels"]), fam["n_families"], wins, bin_s=args.evstats_bin)
    xlsx = event_stats.write_tables(stats, outdir)
    event_stats.plot_family_appearance(stats, outdir / "fig_eventos_aparicion_familias.png")
    event_stats.plot_changes_recurrence(stats, outdir / "fig_eventos_cambios_recurrencia.png")

    res = stats["resumen"]

    def g(metric):
        return res[(res["metrica"] == metric) & (res["familia"] == "todas")].iloc[0]

    print(f"[eventos] Estadística de familias en {len(wins)} evento(s): antes = [-{args.win_before:.0f}, 0) s, después = [0, +{args.win_after:.0f}] s")
    for metric, label in (("tasa_ciclos_por_min", "ciclos por minuto"), ("frac_cambios", "fracción de cambios de familia"),
                          ("frac_recurrencias", "fracción de recurrencias"), ("racha_media", "racha media (ciclos)")):
        x = g(metric)
        p = f"{x.p_wilcoxon:.3g}" if np.isfinite(x.p_wilcoxon) else "n/d"
        print(f"          {label}: antes {x.media_antes:.3g} | después {x.media_despues:.3g} | p Wilcoxon {p}")
    xe = g("frac_eventos_con_cambio_de_familia_en_el_evento")
    print(f"          Cambio de familia justo en el evento: {xe.media_despues * 100:.0f} % de los eventos")
    if stats["raw"]["overlap"]:
        print("          Aviso: hay ventanas traslapadas; un ciclo puede contar en varios eventos y las p serán optimistas.")
    print("          Guardado: " + (xlsx.name + ", " if xlsx else "") + "estadistica_eventos/*.csv, "
          "fig_eventos_aparicion_familias.png, fig_eventos_cambios_recurrencia.png")
    if not xlsx:
        print("          (No se creó el Excel porque falta openpyxl: pip install openpyxl; los CSV sí se guardaron.)")


def _run_angular(args, outdir, spike_times, spike_clusters, cluster_ids_orig, reference_signal, pop_tbins, phase_pop, fam):
    """Histogramas angulares de fase preferida: global y, si hay familias, uno por familia."""
    method = args.angular_phase
    if method == "hilbert" and phase_pop is None:
        print("[angular] Aviso: --angular_phase hilbert necesita la fase de Hilbert (no disponible con --no_phase); "
              "se usa la fase por eventos.")
        method = "event"
    print(f"[angular] Histograma angular de fase preferida (fase {'por eventos' if method == 'event' else 'de Hilbert'})...")

    common = dict(n_bins=100, alpha=args.angular_alpha, min_L=args.angular_min_L, pref=args.angular_pref)
    onsets = offsets = valid = None
    if method == "event":
        bursts = clustering.detect_bursts(
            reference_signal, pop_tbins, threshold_frac=args.burst_threshold_frac,
            min_distance_s=args.burst_min_distance, min_duration_s=args.burst_min_duration,
            min_peak_frac_of_max=args.burst_min_peak_frac, min_peak_height=args.burst_min_peak_height)
        onsets, offsets = polar.burst_events(bursts)
        if len(onsets) < 3:
            print("[angular] Se detectaron muy pocas ráfagas para definir la fase; se omite el histograma angular.")
            return
        valid = np.append(polar._valid_cycles(onsets, offsets), False)
        per = np.diff(onsets)
        print(f"          {len(onsets)} ciclos detectados; periodo mediano {np.median(per):.2f} s "
              f"({1 / np.median(per):.2f} Hz); ráfaga mediana {np.median(offsets - onsets):.2f} s")
        print("          Si esto no coincide con tu ritmo, ajusta --burst_min_distance (algo menos que el periodo real) "
              "y --burst_min_peak_frac.")

    def analyze(st, sc, cycle_mask=None):
        if method == "event":
            return polar.analyze_phase_tuning(st, sc, cluster_ids_orig, "event", onsets=onsets, offsets=offsets,
                                              cycle_mask=cycle_mask, **common)
        return polar.analyze_phase_tuning(st, sc, cluster_ids_orig, "hilbert", phase_t=pop_tbins, phase=phase_pop, **common)

    results = {}   # nombre del grupo -> (resultado | None, nº de ciclos)
    res_all = analyze(spike_times, spike_clusters)
    results["todas"] = (res_all, int(valid.sum()) if valid is not None else None)

    if fam is not None and method == "event":
        seg = fam["cycles"]
        cyc_lab = polar.label_event_cycles(onsets, offsets, [c["t_start"] for c in seg], [c["t_end"] for c in seg], fam["labels"])
        sp_lab = polar.spike_cycle_labels(spike_times, onsets, cyc_lab)
        print(f"          {int((cyc_lab >= 0).sum())} de {len(cyc_lab)} ciclos pertenecen a alguna familia")
        for f in range(fam["n_families"]):
            cmask = cyc_lab == f
            m = sp_lab == f
            n_cyc = int((cmask & valid).sum())
            results[f"familia_{f + 1}"] = (analyze(spike_times[m], spike_clusters[m], cmask) if m.any() else None, n_cyc)
    elif fam is not None:
        print("          Aviso: el histograma por familia solo está disponible con la fase por eventos; se genera solo el global.")
    else:
        print("          Para el histograma por familia usa la Pasada 2 (--n_families); aquí se genera solo el global.")

    # --- tabla por neurona y por grupo (formato largo) y conteos del histograma ---
    names = {"todas": "Todas las neuronas / ciclos"}
    names.update({k: k.replace("familia_", "Familia ") for k in results if k != "todas"})
    long_rows, groups, counts_cols = [], [], {}
    nb = args.angular_hist_bins
    for key, (res, n_cyc) in results.items():
        if res is None:
            groups.append((names[key], np.array([]), f"sin spikes · {n_cyc} ciclos"))
            counts_cols[key] = np.zeros(nb, dtype=int)
            continue
        t = res["table"]
        tt = t.copy()
        tt.insert(1, "grupo", key)
        long_rows.append(tt)
        ph = t.loc[t["phasic"], "preferred_phase"].values
        groups.append((names[key], ph, f"{len(ph)} neuronas fásicas de {len(t)}" + (f" · {n_cyc} ciclos" if n_cyc is not None else "")))
        counts_cols[key] = polar.angular_histogram_counts(ph, nb)[0]
        n_i, n_e = int((t["class"] == "insp").sum()), int((t["class"] == "exp").sum())
        print(f"          {names[key]}: {len(ph)} fásicas ({n_i} en 0..π, {n_e} en -π..0) de {len(t)} neuronas"
              + (f"; {n_cyc} ciclos" if n_cyc is not None else ""))

    if long_rows:
        pd.concat(long_rows).rename(columns={"class": "clase"}).assign(
            clase=lambda d: d["clase"].map({"insp": "fase_0_a_pi", "exp": "fase_-pi_a_0", "tonic": "tonica"})
        ).to_csv(outdir / "angular_hist_por_neurona_y_familia.csv", index=False)
    centers = polar.angular_histogram_counts([], nb)[1]
    pd.DataFrame({"bin_centro_rad": centers, **counts_cols}).to_csv(outdir / "angular_hist_conteos.csv", index=False)

    note = ("rojo: fase 0 a π (" + ("inspiración" if args.resp_csv else "durante la ráfaga") + ")  ·  azul: −π a 0 ("
            + ("espiración" if args.resp_csv else "entre ráfagas") + ")")
    polar.plot_angular_histogram(groups[0][1], outdir / "fig_angular_hist_global.png", n_bins=nb,
                                 title=f"Fase preferida · {groups[0][2]}", note=note)
    made = ["fig_angular_hist_global.png"]
    if len(groups) > 1:
        polar.plot_angular_histograms_grid(groups, outdir / "fig_angular_hist_familias.png", n_bins=nb, note=note)
        made.append("fig_angular_hist_familias.png")

    if args.angular_extras:
        polar.plot_tuning_examples(res_all, outdir / "fig_polar_tuning_curves.png",
                                   labels=("inspiratoria", "espiratoria", "tónica") if args.resp_csv
                                   else ("durante la ráfaga (0 a π)", "entre ráfagas (-π a 0)", "tónica"))
        made.append("fig_polar_tuning_curves.png")
        if polar.plot_phase_tiling(res_all, outdir / "fig_phase_tiling.png"):
            made.append("fig_phase_tiling.png")
    print("          Guardado: " + ", ".join(made + ["angular_hist_por_neurona_y_familia.csv", "angular_hist_conteos.csv"]))


_VIDEO_CTX = {}


def _init_video_worker(ctx):
    """Se ejecuta UNA vez por proceso: guarda los arreglos grandes para que no se reenvíen en cada video."""
    _VIDEO_CTX.clear()
    _VIDEO_CTX.update(ctx)


def _run_video_job(job):
    """Renderiza un video (principal o de un grupo de familias) con los datos del proceso."""
    c = _VIDEO_CTX
    kw = dict(projection=c["projection"], tbins=c["pca_t"], phase=c["video_color"], cmap=c["video_cmap"],
              fn_out=job["fn_out"], dims=c["dims"], t0=job["t0"], tf=job["tf"], **c["common"])
    if job["kind"] == "main":
        animate.animate_trajectory(show_phase=c["show_phase"], **kw)
    else:
        animate.animate_trajectory_with_families(
            cycles=c["cycles"], labels=c["labels"], n_families=c["n_families"],
            resampled=c["draw_resampled"], family_subset=job["pair"], **kw)
    return str(job["fn_out"])


def _make_summary_figures(outdir, pop_tbins, pop_rate, phase_pop, freqs, coh_matrix, stats_df, projection,
                          var_explained, signal_label="Actividad\npoblacional (a.u.)"):
    """(Se conserva por compatibilidad) Figuras resumen del registro completo en `outdir`."""
    outdir = Path(outdir)
    _plot_reference_and_phase(outdir / "fig_population_rate_and_phase.png", pop_tbins, pop_rate, phase_pop, signal_label)
    _plot_static_summaries(outdir, freqs, coh_matrix, stats_df, var_explained)
    lim = float(np.nanmax(np.abs(projection[:, :3])) * 1.05) if projection.shape[1] >= 3 else 1.0
    _plot_projection_preview(outdir / "fig_trajectory_preview_3d.png", projection, [-lim, lim])


def _plot_reference_and_phase(fn_out, tbins, signal, phase, signal_label):
    """Señal de referencia (población o respiración) y, si hay, su fase. Ancho de figura según la duración."""
    duration = tbins[-1] - tbins[0]
    fig_width = float(np.clip(duration / 13.0, 10, 60))
    n_panels = 1 if phase is None else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(fig_width, 2.5 * n_panels + 0.5), sharex=True, squeeze=False)
    axes = axes[:, 0]
    axes[0].plot(tbins, signal, color="k", lw=0.5)
    axes[0].set_ylabel(signal_label)
    axes[0].set_title(f"Tramo de {duration:.1f} s ({tbins[0]:.1f}-{tbins[-1]:.1f} s)")
    if phase is not None:
        axes[1].plot(tbins, phase, color="C0", lw=0.4)
        axes[1].set_ylabel("Fase (rad)")
    axes[-1].set_xlabel("Tiempo (s)")
    fig.tight_layout()
    fig.savefig(fn_out, dpi=150)
    plt.close(fig)


def _plot_projection_preview(fn_out, projection_w, lims):
    """Trayectoria estática 3D (primeras 3 dimensiones) coloreada por orden temporal, con ejes globales."""
    if projection_w.shape[1] < 3 or len(projection_w) == 0:
        return
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    n_preview = min(projection_w.shape[0], 20000)
    sub = np.linspace(0, projection_w.shape[0] - 1, n_preview).astype(int)
    ax.scatter(projection_w[sub, 0], projection_w[sub, 1], projection_w[sub, 2], c=np.arange(len(sub)), cmap="twilight", s=1)
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_zlim(lims)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
    fig.tight_layout()
    fig.savefig(fn_out, dpi=150)
    plt.close(fig)


def _plot_static_summaries(outdir, freqs, coh_matrix, stats_df, var_explained):
    """Figuras que no dependen del tiempo: coherencia, fase preferente por neurona, varianza explicada."""
    if coh_matrix is not None and stats_df is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(freqs, coh_matrix.mean(axis=0), color="k")
        ax.fill_between(freqs, coh_matrix.mean(0) - coh_matrix.std(0), coh_matrix.mean(0) + coh_matrix.std(0), alpha=0.2)
        ax.set_xlabel("Frecuencia (Hz)")
        ax.set_ylabel("Coherencia (neurona vs. referencia)")
        ax.set_xlim(0, min(20, freqs.max()))
        fig.tight_layout()
        fig.savefig(outdir / "fig_coherence.png", dpi=150)
        plt.close(fig)

        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(111, projection="polar")
        sc = ax.scatter(stats_df["mean_phase"], stats_df["R"], c=stats_df["R"], cmap="viridis", s=25)
        ax.set_title("Fase preferente y vector strength (R) por neurona")
        fig.colorbar(sc, label="R (vector strength)")
        fig.tight_layout()
        fig.savefig(outdir / "fig_phase_preference_polar.png", dpi=150)
        plt.close(fig)

    # Varianza explicada (solo aplica a PCA; otros métodos no la reportan)
    if var_explained is not None:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(np.arange(1, len(var_explained) + 1), var_explained * 100)
        ax.set_xlabel("Componente principal")
        ax.set_ylabel("% varianza explicada")
        fig.tight_layout()
        fig.savefig(outdir / "fig_pca_variance_explained.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
