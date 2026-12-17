# Trayectorias neuronales (réplica adaptada de Bush et al. 2023 / cibrrig)

## Instalación (una sola vez por PC)
1. Instala Python 3.10 o superior (python.org; marca "Add Python to PATH").
2. En una terminal, dentro de esta carpeta:  `pip install -r requirements.txt`
3. Descarga ffmpeg (https://www.gyan.dev/ffmpeg/builds/) y descomprímelo donde quieras.
   Su ruta se indica en la interfaz (pestaña 4, «Ruta de ffmpeg.exe»); no hace falta editar código.

## Uso con la interfaz gráfica
Doble clic en `iniciar_gui.bat` (o `python gui.py`).
1. Pestaña **Datos**: carpeta de Kilosort (solo neuronas "good", según cluster_KSLabel.tsv actualizado con
   cluster_group.tsv) o un CSV; opcionalmente archivo de eventos y respiración.
2. **Pasada 1** → Ejecutar: calcula la trayectoria y genera `fig_family_dendrogram.png`.
3. Decide cuántas familias hay, escríbelo junto a **Pasada 2** y Ejecutar: familias, gráficas y videos.
Menú Ayuda → «Revisar instalación» comprueba Python, librerías y ffmpeg. «Ver comando» muestra el comando equivalente.

## Uso por terminal
`python run_pipeline.py --help` lista todas las opciones. Ejemplo:
```
python run_pipeline.py --ks_dir CARPETA_KILOSORT --evt_file EVENTOS.op1 --outdir resultados --ndims 10 ^
  --segmentation burst --burst_min_peak_frac 0.4 --n_families 6 --family_pair_size 3 --frame_step 0.15 --n_jobs -1 --workers 6
```

## Contenido
- `gui.py`, `iniciar_gui.bat`: interfaz gráfica (solo usa tkinter, incluido con Python).
- `run_pipeline.py`: el programa (todas las funciones, también desde terminal).
- `ntraj/`: módulos (carga de datos, población/PCA, fase y coherencia, reducción de dimensionalidad,
  familias de curvas, edición de actividad, histogramas angulares de fase, estadística por evento, animaciones, paralelismo).
- `plot_full_duration.py`: gráfica de la señal de referencia de toda la grabación a partir de `pipeline_arrays.npz`.

## Histograma angular de fase preferida (como en Bush & Ramirez 2024, Fig. 1g)
Activa `--angular_hist` (o la casilla en la pestaña «2. Análisis»). Gráfica circular: **ángulo = fase**, **radio = número de
neuronas** cuya fase preferida cae en ese bin (solo neuronas «fásicas»: Rayleigh p < 0.001 y selectividad L ≥ 0.1).
- **Fase por eventos** (la del artículo): 0 al inicio de cada ráfaga o respiración, π al final, y de −π a 0 hasta la siguiente.
  Las ráfagas se detectan en la señal de referencia (actividad poblacional o respiración) con los parámetros `--burst_*`;
  el log dice cuántos ciclos detectó y su periodo: ajusta `--burst_min_distance` (algo menos que el periodo real).
- **Por familia:** con la Pasada 2 (`--n_families`) se genera además un histograma por familia; cada neurona recalcula su fase
  preferida con los spikes de los ciclos de esa familia. Todos comparten el mismo radio máximo para poder compararlos.
- Salidas: `fig_angular_hist_global.png`, `fig_angular_hist_familias.png`, `angular_hist_por_neurona_y_familia.csv`
  (fase preferida de cada neurona en cada grupo) y `angular_hist_conteos.csv` (conteos por bin).
- `--angular_extras` añade las curvas de sintonía polares por neurona y la teselación del ciclo.
- Límite: el criterio fásica/tónica es un sustituto del de Bush (que usa la cota inferior de coherencia multitaper de Chronux).

## Estadística de familias antes y después de cada evento
Activa `--event_stats` (casilla en la pestaña «3. Familias»; necesita `--evt_file` y la Pasada 2 con `--n_families`).
Compara, para cada evento, el periodo ANTES `[t - win_before, t)` con el periodo DESPUÉS `[t, t + win_after)`:
- **Aparición:** ciclos de cada familia, proporción y ciclos por minuto; perfil de cada familia alrededor del evento.
- **Cambios y recurrencia:** entre ciclos clasificados consecutivos, cambio = la siguiente es de otra familia, recurrencia = de la
  misma (las dos fracciones suman 1). También la recurrencia esperada por azar, la racha media y la probabilidad de recurrencia
  de cada familia. Matrices de transición (de qué familia a cuál) y si la familia cambia justo en el evento.
- **Resumen entre eventos:** media ± EE, diferencia después − antes y prueba de Wilcoxon pareada por evento (5 o más eventos).
- Salidas: `estadistica_eventos.xlsx` (una hoja por tabla; necesita `openpyxl`), la misma información en CSV dentro de
  `estadistica_eventos/`, `fig_eventos_aparicion_familias.png` y `fig_eventos_cambios_recurrencia.png`.
- Si las ventanas de eventos distintos se traslapan, un ciclo cuenta en varios eventos y las p son optimistas (la hoja `notas` y el
  log lo avisan): usa `--win_before`/`--win_after` menores que la mitad del espaciado entre eventos.

## Rendimiento (PC potente)
`--n_jobs -1` (hilos de cálculo, por defecto), `--workers N` (videos en paralelo: lo que más acelera con muchos
eventos; ~0.5-1 GB de RAM por proceso), `--video_dpi` y `--frame_step` (menos cuadros). Cada corrida imprime líneas
`[tiempo]` con lo que tardó cada etapa. UMAP en paralelo (`--umap_parallel`) deja de ser reproducible.
