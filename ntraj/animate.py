"""
Animación de la trayectoria poblacional en el espacio PCA, coloreada por la fase
de la señal de referencia (equivalente conceptual a cibrrig.videos.make_projection,
pero coloreando por fase de Hilbert de la actividad poblacional en vez de por
velocidad o por una covariable externa).

Requiere ffmpeg instalado en el sistema (disponible por defecto en la mayoría
de instalaciones de conda/linux; en Windows hay que instalarlo y añadirlo al PATH).
"""
from __future__ import annotations
import os
import shutil
import numpy as np
import matplotlib

# Ruta de ffmpeg, en este orden de prioridad:
#   1) la variable de entorno NTRAJ_FFMPEG (la GUI la rellena desde su campo "Ruta de ffmpeg"),
#   2) la ruta de abajo, si existe en esta PC,
#   3) el ffmpeg que haya en el PATH del sistema.
_FFMPEG = os.environ.get("NTRAJ_FFMPEG") or r"C:\Users\idiaj\Downloads\ffmpeg-9.0.1-full_build\bin\ffmpeg.exe"
if not os.path.exists(_FFMPEG):
    _FFMPEG = shutil.which("ffmpeg") or _FFMPEG
matplotlib.rcParams['animation.ffmpeg_path'] = _FFMPEG
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def animate_trajectory(
    projection,
    tbins,
    phase,
    fn_out,
    dims=(0, 1, 2),
    t0=None,
    tf=None,
    fps=30,
    frame_step=0.02,
    trail_seconds=1.0,
    history_seconds=None,
    cmap="twilight",
    figsize=(6, 6),
    dpi=150,
    rotate=True,
    azim_speed=12.0,
    elev_speed=0.0,
    elev0=20,
    azim0=-60,
    style="dark_background",
    lims=None,
    point_size=18,
    trail_lw=2.5,
    history_lw=0.6,
    history_alpha=0.25,
    show_phase=True,
):
    """
    Genera un video .mp4 de la trayectoria de la población en el espacio PCA
    (2D o 3D según `dims`), coloreada por la fase de referencia.

    Args:
        projection (np.ndarray): [tiempo x n_dims_pca], salida de population.project_pca.
        tbins (np.ndarray): tiempos (s) de cada fila de `projection`.
        phase (np.ndarray): fase de referencia (rad), MISMA base de tiempo que tbins
            (usar phase_coherence.instantaneous_phase sobre una señal ya remuestreada a tbins).
        fn_out (str | Path): ruta de salida .mp4.
        dims (tuple): 2 o 3 índices de componentes principales a graficar.
        t0, tf (float): ventana de tiempo a animar (por defecto: todo el registro).
        fps (int): cuadros por segundo del video.
        frame_step (float): separación temporal (s) entre cuadros -> controla la
            velocidad de reproducción relativa a tiempo real (frame_step*fps = "velocidad").
        trail_seconds (float): duración de la "cola" opaca y gruesa que marca el presente.
        history_seconds (float | None): cuánto historial tenue de trayectoria dejar visible
            detrás de la cola. None = toda la trayectoria previa dentro de [t0,tf].
        cmap (str): colormap CÍCLICO recomendado para fase (twilight, hsv, twilight_shifted).
        rotate (bool): si es True y dims tiene 3 elementos, rota la cámara 3D con el tiempo.
        lims (list[min,max] | None): límites de los 2-3 ejes (mismos para todos). Si None se infieren.

    Returns:
        None (escribe fn_out)
    """
    dims = list(dims)
    is_3d = len(dims) == 3
    t0 = tbins[0] if t0 is None else t0
    tf = tbins[-1] if tf is None else tf

    s0, sf = np.searchsorted(tbins, [t0, tf])
    X = projection[s0:sf, dims]
    t = tbins[s0:sf]
    ph = phase[s0:sf]

    if lims is None:
        lim = np.nanmax(np.abs(X)) * 1.05
        lims = [-lim, lim]

    frame_times = np.arange(t[0], t[-1], frame_step)
    norm = matplotlib.colors.Normalize(vmin=-np.pi, vmax=np.pi)
    colormap = plt.get_cmap(cmap)

    plt.style.use(style)
    fig = plt.figure(figsize=figsize, dpi=dpi)
    if is_3d:
        ax = fig.add_subplot(111, projection="3d")
        ax.set_xlim(lims); ax.set_ylim(lims); ax.set_zlim(lims)
        ax.set_xlabel(f"PC{dims[0]+1}"); ax.set_ylabel(f"PC{dims[1]+1}"); ax.set_zlabel(f"PC{dims[2]+1}")
        ax.view_init(elev=elev0, azim=azim0)
    else:
        ax = fig.add_subplot(111)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel(f"PC{dims[0]+1}"); ax.set_ylabel(f"PC{dims[1]+1}")
        ax.set_aspect("equal")

    history_collection = Line3DCollection([], lw=history_lw, alpha=history_alpha) if is_3d else \
        matplotlib.collections.LineCollection([], lw=history_lw, alpha=history_alpha)
    ax.add_collection(history_collection)

    if is_3d:
        trail_line, = ax.plot([], [], [], lw=trail_lw)
        head_point = ax.scatter([], [], [], s=point_size)
    else:
        trail_line, = ax.plot([], [], lw=trail_lw)
        head_point = ax.scatter([], [], s=point_size)

    time_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes) if is_3d else \
        ax.text(0.02, 0.95, "", transform=ax.transAxes)

    def _segments(idx_end, idx_start=0):
        pts = X[idx_start:idx_end]
        if len(pts) < 2:
            return np.empty((0, 2, len(dims)))
        return np.stack([pts[:-1], pts[1:]], axis=1)

    def init():
        history_collection.set_segments([])
        if is_3d:
            trail_line.set_data([], [])
            trail_line.set_3d_properties([])
        else:
            trail_line.set_data([], [])
        return (history_collection, trail_line, head_point, time_text)

    def update(frame_t):
        idx_now = np.searchsorted(t, frame_t)
        idx_trail = np.searchsorted(t, frame_t - trail_seconds)
        idx_hist_start = 0 if history_seconds is None else np.searchsorted(t, frame_t - history_seconds)

        # historial tenue coloreado por fase, del inicio (o history_seconds atrás) hasta el inicio de la cola
        hist_segs = _segments(idx_trail, idx_hist_start)
        history_collection.set_segments(hist_segs)
        if len(hist_segs) > 0:
            seg_phase = ph[idx_hist_start: idx_hist_start + len(hist_segs)]
            history_collection.set_color(colormap(norm(seg_phase)))

        # cola reciente, opaca, gruesa
        trail_pts = X[idx_trail:idx_now]
        if is_3d:
            trail_line.set_data(trail_pts[:, 0], trail_pts[:, 1])
            trail_line.set_3d_properties(trail_pts[:, 2])
        else:
            trail_line.set_data(trail_pts[:, 0], trail_pts[:, 1])
        if len(trail_pts) > 0:
            current_phase = ph[min(idx_now, len(ph) - 1)]
            trail_line.set_color(colormap(norm(current_phase)))

            if is_3d:
                head_point._offsets3d = (trail_pts[-1:, 0], trail_pts[-1:, 1], trail_pts[-1:, 2])
            else:
                head_point.set_offsets(trail_pts[-1:, :2])
            head_point.set_color([colormap(norm(current_phase))])

        if show_phase:
            time_text.set_text(f"t = {frame_t:0.2f} s   fase = {ph[min(idx_now, len(ph)-1)]:+.2f} rad")
        else:
            time_text.set_text(f"t = {frame_t:0.2f} s")

        if is_3d and rotate:
            # azim_speed/elev_speed en grados por segundo
            ax.view_init(
                elev=elev0 + elev_speed * (frame_t - t[0]),
                azim=azim0 + azim_speed * (frame_t - t[0]),
            )

        return (history_collection, trail_line, head_point, time_text)

    anim = FuncAnimation(fig, update, frames=frame_times, init_func=init, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=3000)
    anim.save(str(fn_out), writer=writer, dpi=dpi)
    plt.close(fig)


def _family_color_list(cmap_families, n_families):
    """Colores discretos y bien distinguibles por familia (indexado directo, no interpolado)."""
    return [plt.get_cmap(cmap_families)(fam % 10) for fam in range(max(n_families, 1))]


def plot_dendrogram(
    Z,
    fn_out,
    figsize=(14, 5),
    dpi=150,
    style="dark_background",
    color_threshold=None,
    title="Dendrograma de similitud de forma entre ciclos",
):
    """
    Grafica el árbol jerárquico (equivalente a `dendrogram(Z)` en MATLAB), para
    que puedas inspeccionar visualmente cuántas familias hay antes de decidir
    el corte (n_families).

    Args:
        Z (np.ndarray): matriz de enlace, salida de clustering.build_linkage.
        fn_out (str | Path): ruta de salida .png.
        color_threshold (float | None): distancia a partir de la cual scipy colorea
            ramas distintas. Si None, usa el default de scipy (0.7 * max distancia).
    """
    from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram

    plt.style.use(style)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    scipy_dendrogram(Z, color_threshold=color_threshold, no_labels=True, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Ciclos individuales")
    ax.set_ylabel("Distancia de separación (forma)")
    fig.tight_layout()
    fig.savefig(fn_out, dpi=dpi)
    plt.close(fig)


def plot_family_overview(
    projection,
    cycles,
    labels,
    n_families,
    fn_out,
    dims=(0, 1, 2),
    figsize_per_panel=4.0,
    dpi=150,
    style="dark_background",
    cmap_families="tab10",
    lims=None,
    resampled=None,
):
    """
    Imagen estática: una cuadrícula con un panel 3D por familia (mostrando todos
    los ciclos de esa familia superpuestos, semitransparentes), más un panel
    adicional con todas las familias juntas, cada una en su color.

    Args:
        projection (np.ndarray): [tiempo x n_dims_pca], proyección PCA completa.
        cycles (list[dict]): salida de clustering.segment_cycles o detect_bursts+map_segments_to_index.
        labels (np.ndarray): [n_cycles], id de familia de cada ciclo (clustering.cluster_cycles).
        n_families (int): número de familias.
        fn_out (str | Path): ruta de salida .png.
        dims (tuple): 3 índices de PCs a graficar.
        resampled (np.ndarray | None): [n_cycles x n_points x len(dims)], salida de
            clustering.resample_cycles. Si se da, se dibuja la versión re-muestreada
            (duración normalizada) en vez del segmento crudo — recomendado al usar
            segmentación por ráfaga (burst), para comparar formas de igual duración visual.
    """
    dims = list(dims)
    is_3d = len(dims) == 3
    colors = _family_color_list(cmap_families, n_families)

    def _get_pts(i, c):
        if resampled is not None:
            return resampled[i]
        return projection[c["start_idx"]:c["end_idx"]][:, dims]

    if lims is None:
        all_pts = projection[:, dims]
        lim = np.nanmax(np.abs(all_pts)) * 1.05
        lims = [-lim, lim]

    n_panels = n_families + 1  # +1 para el panel "todas juntas"
    ncols = int(np.ceil(np.sqrt(n_panels)))
    nrows = int(np.ceil(n_panels / ncols))

    plt.style.use(style)
    fig = plt.figure(figsize=(figsize_per_panel * ncols, figsize_per_panel * nrows), dpi=dpi)

    def _new_ax(idx):
        return fig.add_subplot(nrows, ncols, idx, projection="3d") if is_3d else fig.add_subplot(nrows, ncols, idx)

    # Panel de overview: todas las familias juntas
    ax0 = _new_ax(1)
    for fam in range(n_families):
        for i, (c, lab) in enumerate(zip(cycles, labels)):
            if lab != fam:
                continue
            pts = _get_pts(i, c)
            if is_3d:
                ax0.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=colors[fam], alpha=0.35, lw=0.8)
            else:
                ax0.plot(pts[:, 0], pts[:, 1], color=colors[fam], alpha=0.35, lw=0.8)
    ax0.set_title(f"Todas las familias (n={n_families})")
    if is_3d:
        ax0.set_xlim(lims); ax0.set_ylim(lims); ax0.set_zlim(lims)
    else:
        ax0.set_xlim(lims); ax0.set_ylim(lims)

    # Un panel por familia
    for fam in range(n_families):
        ax = _new_ax(fam + 2)
        n_members = 0
        for i, (c, lab) in enumerate(zip(cycles, labels)):
            if lab != fam:
                continue
            n_members += 1
            pts = _get_pts(i, c)
            if is_3d:
                ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=colors[fam], alpha=0.4, lw=0.8)
            else:
                ax.plot(pts[:, 0], pts[:, 1], color=colors[fam], alpha=0.4, lw=0.8)
        ax.set_title(f"Familia {fam+1} (n={n_members} ciclos)")
        if is_3d:
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_zlim(lims)
        else:
            ax.set_xlim(lims); ax.set_ylim(lims)

    fig.tight_layout()
    fig.savefig(fn_out, dpi=dpi)
    plt.close(fig)


def animate_trajectory_with_families(
    projection,
    tbins,
    phase,
    cycles,
    labels,
    n_families,
    fn_out,
    dims=(0, 1, 2),
    t0=None,
    tf=None,
    fps=30,
    frame_step=0.02,
    trail_seconds=1.0,
    history_seconds=15.0,
    cmap="twilight",
    cmap_families="tab10",
    dpi=130,
    rotate=True,
    azim_speed=12.0,
    elev0=20,
    azim0=-60,
    style="dark_background",
    lims=None,
    point_size=18,
    trail_lw=2.5,
    resampled=None,
    family_subset=None,
):
    """
    Igual que `animate_trajectory`, pero con paneles adicionales (uno por familia)
    donde cada ciclo/ráfaga aparece dibujado (en el color de su familia) en el
    momento REAL en que TERMINA de trazarse en el panel principal — como si se
    fuera "clasificando" en vivo. El panel principal siempre reproduce en tiempo
    real (mismos timestamps que tus datos); solo lo que se dibuja en los paneles
    de familia puede venir normalizado en duración (ver `resampled`).

    Args:
        cycles, labels, n_families: salida de clustering.segment_cycles/detect_bursts
            + cluster_cycles o labels_from_linkage.
        resampled (np.ndarray | None): [n_cycles x n_points x len(dims)], salida de
            clustering.resample_cycles. Si se da, los paneles de familia dibujan la
            versión re-muestreada (duración normalizada) de cada ciclo/ráfaga en vez
            del segmento crudo de duración variable — recomendado para segmentación
            por ráfaga (burst), así todas se ven "durando lo mismo" en su panel,
            aunque en el panel principal ocurrieron en su tiempo real.
        family_subset (list[int] | None): si se da, SOLO se dibujan paneles para estas
            familias (por su id 0-indexado), con paneles más grandes (menos paneles =
            más espacio cada uno). Los ciclos de familias fuera del subconjunto no se
            dibujan en ningún panel (siguen sin aparecer en ese video en particular).
            Los colores se mantienen consistentes con el total de `n_families`, para
            que el mismo color de familia se vea igual en todos los videos generados.
            Por defecto (None) se incluyen todas las familias en un solo video.
        (resto de argumentos: ver animate_trajectory)
    """
    dims = list(dims)
    is_3d = len(dims) == 3
    t0 = tbins[0] if t0 is None else t0
    tf = tbins[-1] if tf is None else tf
    panel_ids = list(range(n_families)) if family_subset is None else list(family_subset)

    s0, sf = np.searchsorted(tbins, [t0, tf])
    X = projection[s0:sf, dims]
    t = tbins[s0:sf]
    ph = phase[s0:sf]

    # Ciclos completamente contenidos en la ventana [t0,tf) Y cuya familia está en
    # panel_ids, ordenados por su fin. Se conserva su índice original `i` para
    # poder recuperar resampled[i] si aplica.
    active_cycles = [
        (i, c, lab) for i, (c, lab) in enumerate(zip(cycles, labels))
        if c["start_idx"] >= s0 and c["end_idx"] <= sf and lab in panel_ids
    ]
    active_cycles.sort(key=lambda x: x[1]["end_idx"])

    if lims is None:
        lim = np.nanmax(np.abs(X)) * 1.05
        lims = [-lim, lim]

    frame_times = np.arange(t[0], t[-1], frame_step)
    norm = matplotlib.colors.Normalize(vmin=-np.pi, vmax=np.pi)
    colormap = plt.get_cmap(cmap)
    fam_colors = _family_color_list(cmap_families, n_families)  # tamaño completo: color consistente entre videos

    plt.style.use(style)
    ncols_fam = int(np.ceil(np.sqrt(len(panel_ids))))
    nrows_fam = int(np.ceil(len(panel_ids) / ncols_fam))
    fig = plt.figure(figsize=(6 + 3 * ncols_fam, max(6, 3 * nrows_fam)), dpi=dpi)
    gs = fig.add_gridspec(nrows_fam, ncols_fam + 3, wspace=0.35, hspace=0.4)

    main_ax = fig.add_subplot(gs[:, :3], projection="3d" if is_3d else None)
    if is_3d:
        main_ax.set_xlim(lims); main_ax.set_ylim(lims); main_ax.set_zlim(lims)
        main_ax.set_xlabel(f"PC{dims[0]+1}"); main_ax.set_ylabel(f"PC{dims[1]+1}"); main_ax.set_zlabel(f"PC{dims[2]+1}")
        main_ax.view_init(elev=elev0, azim=azim0)
    else:
        main_ax.set_xlim(lims); main_ax.set_ylim(lims); main_ax.set_aspect("equal")

    fam_axes = {}  # mapea family_id (original, 0-indexado) -> eje de su panel
    for idx, fam in enumerate(panel_ids):
        r, c = divmod(idx, ncols_fam)
        ax = fig.add_subplot(gs[r, 3 + c], projection="3d" if is_3d else None)
        if is_3d:
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_zlim(lims)
        else:
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
        ax.set_title(f"Familia {fam+1}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        if is_3d:
            ax.set_zticks([])
        fam_axes[fam] = ax

    history_collection = (Line3DCollection([], lw=0.6, alpha=0.25) if is_3d else
                           matplotlib.collections.LineCollection([], lw=0.6, alpha=0.25))
    main_ax.add_collection(history_collection)
    if is_3d:
        trail_line, = main_ax.plot([], [], [], lw=trail_lw)
        head_point = main_ax.scatter([], [], [], s=point_size)
    else:
        trail_line, = main_ax.plot([], [], lw=trail_lw)
        head_point = main_ax.scatter([], [], s=point_size)
    time_text = (main_ax.text2D(0.02, 0.95, "", transform=main_ax.transAxes) if is_3d else
                 main_ax.text(0.02, 0.95, "", transform=main_ax.transAxes))

    cycle_cursor = [0]  # índice del próximo ciclo pendiente de "clasificar"

    def _segments(idx_end, idx_start=0):
        pts = X[idx_start:idx_end]
        if len(pts) < 2:
            return np.empty((0, 2, len(dims)))
        return np.stack([pts[:-1], pts[1:]], axis=1)

    def update(frame_t):
        idx_now = np.searchsorted(t, frame_t)
        idx_trail = np.searchsorted(t, frame_t - trail_seconds)
        idx_hist_start = np.searchsorted(t, frame_t - history_seconds)

        hist_segs = _segments(idx_trail, idx_hist_start)
        history_collection.set_segments(hist_segs)
        if len(hist_segs) > 0:
            seg_phase = ph[idx_hist_start: idx_hist_start + len(hist_segs)]
            history_collection.set_color(colormap(norm(seg_phase)))

        trail_pts = X[idx_trail:idx_now]
        if is_3d:
            trail_line.set_data(trail_pts[:, 0], trail_pts[:, 1])
            trail_line.set_3d_properties(trail_pts[:, 2])
        else:
            trail_line.set_data(trail_pts[:, 0], trail_pts[:, 1])
        if len(trail_pts) > 0:
            current_phase = ph[min(idx_now, len(ph) - 1)]
            trail_line.set_color(colormap(norm(current_phase)))
            if is_3d:
                head_point._offsets3d = (trail_pts[-1:, 0], trail_pts[-1:, 1], trail_pts[-1:, 2])
            else:
                head_point.set_offsets(trail_pts[-1:, :2])
            head_point.set_color([colormap(norm(current_phase))])

        time_text.set_text(f"t = {frame_t:0.2f} s")

        if is_3d and rotate:
            main_ax.view_init(elev=elev0, azim=azim0 + azim_speed * (frame_t - t[0]))

        # Añadir a su panel de familia cualquier ciclo que ya haya terminado de trazarse
        # (en tiempo REAL: se dispara justo cuando su fin real ya quedó atrás en el panel principal)
        abs_idx_now = s0 + idx_now
        while cycle_cursor[0] < len(active_cycles) and active_cycles[cycle_cursor[0]][1]["end_idx"] <= abs_idx_now:
            i, c, lab = active_cycles[cycle_cursor[0]]
            pts = resampled[i] if resampled is not None else projection[c["start_idx"]:c["end_idx"]][:, dims]
            ax = fam_axes[lab]  # lab está garantizado en panel_ids por el filtro de active_cycles
            if is_3d:
                ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=fam_colors[lab], alpha=0.5, lw=0.8)
            else:
                ax.plot(pts[:, 0], pts[:, 1], color=fam_colors[lab], alpha=0.5, lw=0.8)
            cycle_cursor[0] += 1

        return (history_collection, trail_line, head_point, time_text)

    anim = FuncAnimation(fig, update, frames=frame_times, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=3000)
    anim.save(str(fn_out), writer=writer, dpi=dpi)
    plt.close(fig)


def _lighten_color(color, amount=0.6):
    """Aclara un color RGBA mezclándolo hacia blanco (amount=0 sin cambio, 1=blanco puro)."""
    r, g, b, a = color
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount, a)


def plot_family_mean_trajectories(
    resampled,
    labels,
    n_families,
    means,
    fn_out,
    dims=(0, 1, 2),
    figsize_per_panel=4.0,
    dpi=150,
    style="dark_background",
    cmap_families="tab10",
    lims=None,
    show_members=True,
    member_alpha=0.35,
    member_lighten=0.55,
    mean_lw=2.0,
    member_lw=0.5,
):
    """
    Imagen final: UN PANEL POR FAMILIA (cuadrícula, todos en la misma imagen), cada
    uno mostrando su trayectoria PROMEDIO (línea delgada) por encima de las
    "desviaciones" — las trayectorias individuales de todos los ciclos/ráfagas
    que formaron esa familia — dibujadas en un tono más claro del mismo color,
    de fondo.

    Args:
        resampled (np.ndarray): [n_cycles x n_points x n_dims], salida de resample_cycles.
        labels (np.ndarray): [n_cycles], familia de cada ciclo.
        n_families (int): número de familias.
        means (np.ndarray): [n_families x n_points x n_dims], salida de
            clustering.mean_trajectory_per_family.
        fn_out (str | Path): ruta de salida .png.
        dims (tuple): 2 o 3 índices de PCs/dimensiones a graficar (deben coincidir
            con las usadas al generar `resampled`/`means`).
        show_members (bool): si True, dibuja también cada ciclo individual (las
            "desviaciones"), en un tono más claro, detrás de la curva promedio.
        member_lighten (float): 0-1, qué tan claro se ve el color de las desviaciones
            respecto al color de la familia (0=igual de intenso, 1=blanco).
        mean_lw / member_lw: grosor de la línea promedio y de las desviaciones individuales.
    """
    dims = list(dims)
    is_3d = len(dims) == 3
    base_colors = _family_color_list(cmap_families, n_families)
    light_colors = [_lighten_color(c, member_lighten) for c in base_colors]

    if lims is None:
        lim = np.nanmax(np.abs(resampled)) * 1.05
        lims = [-lim, lim]

    ncols = int(np.ceil(np.sqrt(n_families)))
    nrows = int(np.ceil(n_families / ncols))

    plt.style.use(style)
    fig = plt.figure(figsize=(figsize_per_panel * ncols, figsize_per_panel * nrows), dpi=dpi)

    for fam in range(n_families):
        ax = fig.add_subplot(nrows, ncols, fam + 1, projection="3d" if is_3d else None)
        if is_3d:
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_zlim(lims)
        else:
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")

        n_members = int(np.sum(labels == fam))

        if show_members:
            for i in range(len(labels)):
                if labels[i] != fam:
                    continue
                pts = resampled[i]
                if is_3d:
                    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=light_colors[fam], alpha=member_alpha, lw=member_lw)
                else:
                    ax.plot(pts[:, 0], pts[:, 1], color=light_colors[fam], alpha=member_alpha, lw=member_lw)

        mean_pts = means[fam]
        if not np.any(np.isnan(mean_pts)):
            if is_3d:
                ax.plot(mean_pts[:, 0], mean_pts[:, 1], mean_pts[:, 2], color=base_colors[fam], lw=mean_lw)
            else:
                ax.plot(mean_pts[:, 0], mean_pts[:, 1], color=base_colors[fam], lw=mean_lw)

        ax.set_title(f"Familia {fam+1} (n={n_members})")

    fig.suptitle("Trayectoria promedio por familia (línea) sobre sus desviaciones individuales (tono claro)")
    fig.tight_layout()
    fig.savefig(fn_out, dpi=dpi)
    plt.close(fig)


def plot_signal_and_phase_colored_by_family(
    tbins,
    signal,
    phase,
    time_labels,
    n_families,
    fn_out,
    signal_label="Actividad poblacional (a.u.)",
    cmap_families="tab10",
    unclassified_color="0.5",
    dpi=150,
    style="dark_background",
):
    """
    Igual que la figura de señal de referencia + fase (registro completo), pero
    coloreando cada tramo de tiempo según a qué familia pertenece (mismos colores
    que sus paneles y video). Los tramos no clasificados (fuera de cualquier ciclo,
    o descartados por longitud de arco mínima) se dibujan en gris neutro.

    Args:
        tbins, signal, phase: la señal de referencia (población o respiración) y su
            fase, en la misma base de tiempo.
        time_labels (np.ndarray): salida de clustering.label_time_axis (mismo largo
            que tbins), familia (o -1) de cada instante.
        n_families (int): número de familias.
        signal_label (str): etiqueta del eje Y del panel superior (cambia según se
            use actividad poblacional o respiración como referencia).
    """
    colors = _family_color_list(cmap_families, n_families)
    duration = tbins[-1] - tbins[0]
    fig_width = float(np.clip(duration / 13.0, 10, 60))

    def _plot_colored(ax, y):
        start = 0
        n = len(tbins)
        for i in range(1, n + 1):
            if i == n or time_labels[i] != time_labels[start]:
                lab = time_labels[start]
                color = colors[lab] if lab >= 0 else unclassified_color
                ax.plot(tbins[start:i], y[start:i], color=color, lw=0.7)
                start = i

    plt.style.use(style)
    n_panels = 1 if phase is None else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(fig_width, 2.5 * n_panels + 0.5), sharex=True, dpi=dpi, squeeze=False)
    axes = axes[:, 0]

    _plot_colored(axes[0], signal)
    axes[0].set_ylabel(signal_label)
    axes[0].set_title(f"Tramo {tbins[0]:.1f}-{tbins[-1]:.1f} s ({duration:.1f} s), coloreado por familia")

    if phase is not None:
        _plot_colored(axes[1], phase)
        axes[1].set_ylabel("Fase (rad)")
    axes[-1].set_xlabel("Tiempo (s)")

    handles = [plt.Line2D([0], [0], color=colors[f], lw=2, label=f"Familia {f+1}") for f in range(n_families)]
    handles.append(plt.Line2D([0], [0], color=unclassified_color, lw=2, label="Sin clasificar"))
    axes[0].legend(handles=handles, loc="upper right", fontsize=7, ncol=min(n_families + 1, 6))

    fig.tight_layout()
    fig.savefig(fn_out, dpi=dpi)
    plt.close(fig)


def plot_flatten_comparison(tbins, original, edited, flat_mask, fn_out, t0=None, tf=None, dpi=150, style="dark_background"):
    """
    Figura de diagnóstico para --flatten_bursts: compara la actividad agregada
    (suma de todas las neuronas, a la resolución usada para la trayectoria) ANTES
    y DESPUÉS de aplanar las ráfagas, para confirmar visualmente qué se editó.
    Las zonas aplanadas se resaltan con una franja sombreada en el panel inferior.

    Args:
        tbins (np.ndarray): tiempos (s), base de pca_prep["tbins"].
        original (np.ndarray): suma de pca_prep["raster_scaled"] a través de neuronas (sin editar).
        edited (np.ndarray): suma de raster_for_trajectory a través de neuronas (ya aplanada).
        flat_mask (np.ndarray bool): [len(tbins)], True donde se aplanó.
        fn_out (str | Path): ruta de salida .png.
        t0, tf (float | None): si se dan, recorta la figura a ese tramo de tiempo (s)
            — útil porque las ráfagas suelen durar fracciones de segundo, invisibles
            como "planas" en una vista de la grabación completa (cientos de segundos
            comprimidos en una imagen angosta). Usa un tramo corto (p.ej. 15-20s)
            para confirmar visualmente que el aplanado sí es constante.
    """
    if t0 is not None or tf is not None:
        s0, sf = np.searchsorted(tbins, [t0 if t0 is not None else tbins[0], tf if tf is not None else tbins[-1]])
        tbins, original, edited, flat_mask = tbins[s0:sf], original[s0:sf], edited[s0:sf], flat_mask[s0:sf]

    duration = tbins[-1] - tbins[0]
    fig_width = float(np.clip(duration / 13.0, 10, 60)) if duration > 30 else max(8.0, duration * 0.6)

    plt.style.use(style)
    fig, axes = plt.subplots(2, 1, figsize=(fig_width, 5), sharex=True, dpi=dpi)

    axes[0].plot(tbins, original, color="0.6", lw=0.8)
    axes[0].set_ylabel("Original")
    zoom_note = f" (zoom: {tbins[0]:.1f}-{tbins[-1]:.1f}s)" if (t0 is not None or tf is not None) else ""
    axes[0].set_title(f"Actividad agregada usada para la trayectoria — antes vs. después de --flatten_bursts{zoom_note}")

    axes[1].plot(tbins, edited, color="C1", lw=0.8)
    ymin, ymax = axes[1].get_ylim()
    axes[1].fill_between(tbins, ymin, ymax, where=flat_mask, color="C1", alpha=0.12, step="pre")
    axes[1].set_ylim(ymin, ymax)
    axes[1].set_ylabel("Aplanada")
    axes[1].set_xlabel("Tiempo (s)")

    fig.tight_layout()
    fig.savefig(fn_out, dpi=dpi)
    plt.close(fig)


def plot_shape_metrics_over_time(
    seg_times,
    arclengths,
    areas,
    kept_mask,
    fn_out,
    labels_kept=None,
    n_families=None,
    arclen_threshold=None,
    cum_t=None,
    cum_arclength=None,
    cmap_families="tab10",
    dpi=150,
    style="dark_background",
):
    """
    Longitud de arco y área de cada ciclo/ráfaga a lo largo del tiempo (un punto
    por segmento, ubicado en su instante central), más la longitud de arco
    ACUMULADA de toda la trayectoria.

    Paneles (mismo eje de tiempo):
        1) longitud de arco de cada segmento, con la línea del umbral mínimo
           (--family_min_arclength*) para ver qué quedó fuera;
        2) área encerrada por cada segmento;
        3) longitud de arco acumulada de toda la trayectoria (si se dan cum_t y cum_arclength).

    Los segmentos descartados por longitud de arco mínima se marcan con una "x" gris.
    Si se dan `labels_kept` y `n_families`, los segmentos conservados se colorean
    por familia; si no, todos van en un solo color.

    Args:
        seg_times (np.ndarray): [n_segmentos], tiempo central (s) de cada segmento (TODOS, antes del filtro).
        arclengths, areas (np.ndarray): [n_segmentos], métricas de cada segmento.
        kept_mask (np.ndarray bool): [n_segmentos], True si el segmento pasó el filtro.
        labels_kept (np.ndarray | None): [kept_mask.sum()], familia (0-indexada) de cada segmento conservado.
        arclen_threshold (float | None): umbral usado, se dibuja como línea punteada.
    """
    seg_times = np.asarray(seg_times)
    kept_mask = np.asarray(kept_mask, dtype=bool)
    duration = (seg_times.max() - seg_times.min()) if len(seg_times) else 1.0
    fig_width = float(np.clip(duration / 13.0, 10, 60))

    if labels_kept is not None and n_families:
        fam_colors = _family_color_list(cmap_families, n_families)
        kept_colors = [fam_colors[l] for l in labels_kept]
    else:
        kept_colors = "C1"

    n_panels = 3 if cum_t is not None else 2
    plt.style.use(style)
    fig, axes = plt.subplots(n_panels, 1, figsize=(fig_width, 2.8 * n_panels + 0.6), sharex=True, dpi=dpi)

    def _scatter(ax, y):
        ax.vlines(seg_times[kept_mask], 0, y[kept_mask], colors="0.35", lw=0.4)
        ax.scatter(seg_times[kept_mask], y[kept_mask], c=kept_colors, s=14, zorder=3)
        if (~kept_mask).any():
            ax.scatter(seg_times[~kept_mask], y[~kept_mask], marker="x", c="0.55", s=14, zorder=3)

    _scatter(axes[0], np.asarray(arclengths))
    if arclen_threshold is not None:
        axes[0].axhline(arclen_threshold, color="w", ls="--", lw=0.8)
        axes[0].text(0.005, arclen_threshold, " umbral mínimo", transform=axes[0].get_yaxis_transform(),
                     va="bottom", fontsize=7, color="w")
    axes[0].set_ylabel("Longitud de arco\npor segmento (u)")
    axes[0].set_title("Longitud de arco y área de cada ciclo/ráfaga a lo largo del tiempo  (x gris = descartado por arco mínimo)")

    _scatter(axes[1], np.asarray(areas))
    axes[1].set_ylabel("Área encerrada\npor segmento (u²)")

    if cum_t is not None:
        axes[2].plot(cum_t, cum_arclength, color="C2", lw=0.9)
        axes[2].set_ylabel("Longitud de arco\nacumulada (u)")

    axes[-1].set_xlabel("Tiempo (s)")

    if labels_kept is not None and n_families:
        handles = [plt.Line2D([0], [0], marker="o", ls="", color=fam_colors[f], label=f"Familia {f+1}") for f in range(n_families)]
        handles.append(plt.Line2D([0], [0], marker="x", ls="", color="0.55", label="Descartado"))
        axes[0].legend(handles=handles, loc="upper right", fontsize=7, ncol=min(n_families + 1, 7))

    fig.tight_layout()
    fig.savefig(fn_out, dpi=dpi)
    plt.close(fig)
