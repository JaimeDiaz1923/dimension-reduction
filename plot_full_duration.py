#!/usr/bin/env python3
"""
Genera una figura de la actividad poblacional y la fase a lo largo de TODA
la grabación (no solo los primeros 20s de la vista previa por defecto).

Lee los arrays ya calculados por run_pipeline.py (pipeline_arrays.npz), así
que no vuelve a correr el análisis completo — es rápido.

Uso:
    python plot_full_duration.py --npz resultados/pipeline_arrays.npz --out resultados/fig_full_duration.png
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", default="resultados/pipeline_arrays.npz")
    p.add_argument("--out", default="resultados/fig_full_duration.png")
    p.add_argument("--width", type=float, default=30, help="Ancho de la figura en pulgadas (más ancho = menos compresión visual)")
    args = p.parse_args()

    data = np.load(args.npz)
    pop_tbins = data["pop_tbins"]
    pop_rate = data["pop_rate"]
    phase_on_pca_t = data["phase_on_pca_t"]
    pca_tbins = data["pca_tbins"]

    fig, axes = plt.subplots(2, 1, figsize=(args.width, 6), sharex=True)
    axes[0].plot(pop_tbins, pop_rate, color="k", lw=0.5)
    axes[0].set_ylabel("Actividad\npoblacional (a.u.)")
    axes[0].set_title(f"Registro completo: {pop_tbins[-1]:.1f} s")

    axes[1].plot(pca_tbins, phase_on_pca_t, color="C0", lw=0.4)
    axes[1].set_ylabel("Fase (rad)")
    axes[1].set_xlabel("Tiempo (s)")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Guardado: {args.out}  (tamaño de figura: {args.width}x6 in, considera abrirlo con zoom)")


if __name__ == "__main__":
    main()
