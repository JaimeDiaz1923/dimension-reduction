"""
Reducción de dimensionalidad "enchufable": PCA (comportamiento original, sin
cambios), t-SNE, UMAP, Isomap y LTSA. Todas devuelven exactamente el mismo tipo
de salida (`projection`: [tiempo x ndims]), así que el resto del pipeline
(fase, coherencia, familias, animación) funciona igual sin importar cuál se use.

Diferencia clave entre métodos, importante para elegir bien:
    - PCA, UMAP, Isomap, LTSA: soportan "ajustar en una ventana [t0,tf] y luego
      proyectar TODO el registro" (como hace population.project_pca). Útil para
      grabaciones muy largas: ajustas en un tramo representativo y proyectas el resto
      sin tener que reajustar sobre cientos de miles de puntos.
    - t-SNE: NO soporta proyectar datos nuevos después de ajustado (no tiene
      "transform"). Por eso, para t-SNE, SIEMPRE se ajusta sobre el registro
      completo — se ignoran t0/tf si se dan, y se avisa por consola.

Advertencia de rendimiento: a diferencia de PCA (muy rápido, escala bien),
t-SNE/UMAP/Isomap/LTSA son considerablemente más lentos y su costo crece
rápido con el número de puntos. Con grabaciones largas (decenas de miles de
bins), usa una ventana [t0,tf] acotada para el ajuste (excepto en t-SNE, donde
no aplica) y/o reduce --ndims.
"""
from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding

from .population import _subset_raster  # reutiliza el mismo recorte de ventana que usa PCA

METHODS_WITH_TRANSFORM = {"pca", "umap", "isomap", "ltsa"}
METHODS_WITHOUT_TRANSFORM = {"tsne"}
ALL_METHODS = METHODS_WITH_TRANSFORM | METHODS_WITHOUT_TRANSFORM | {"ldle"}


def reduce_dimensionality(raster, tbins, method="pca", ndims=10, t0=None, tf=None,
                           n_neighbors=15, perplexity=30, random_state=0, n_jobs=1, umap_parallel=False):
    """
    Reduce la dimensionalidad de la matriz [neuronas x tiempo] ya suavizada/escalada,
    con el método elegido, y proyecta TODO el registro sobre ese espacio reducido.

    Args:
        raster (np.ndarray): [neuronas x tiempo], ya suavizado y escalado (sqrt).
        tbins (np.ndarray): tiempos (s) de cada columna de `raster`.
        method (str): 'pca' (default), 'tsne', 'umap', 'isomap', 'ltsa'.
        ndims (int): dimensiones del espacio reducido.
        t0, tf (float | None): ventana de AJUSTE (ver nota sobre t-SNE arriba).
        n_neighbors (int): usado por 'umap', 'isomap', 'ltsa' (tamaño de vecindad local).
        perplexity (float): usado por 'tsne'.
        n_jobs (int): núcleos para isomap/ltsa/tsne (<=0 = todos). PCA ya usa todos los núcleos por su cuenta (BLAS).
        umap_parallel (bool): si True, UMAP usa n_jobs núcleos, pero entonces NO puede fijar la semilla
            (umap-learn lo prohíbe) y cada corrida da una proyección distinta. Por defecto False (reproducible, 1 núcleo).

    Returns:
        projection (np.ndarray): [tiempo x ndims]
        model: el objeto ajustado (para inspección; None si el método no lo soporta tal cual, p.ej. tsne).
        info (dict): metadatos extra específicos del método (p.ej. 'explained_variance_ratio' en PCA).
    """
    method = method.lower()
    from .parallel import resolve_n_jobs
    nj = resolve_n_jobs(n_jobs)
    if method not in ALL_METHODS:
        raise ValueError(f"Método '{method}' no reconocido. Opciones: {sorted(ALL_METHODS)}")

    if method == "ldle":
        raise NotImplementedError(
            "LDLE no está implementado: no existe un paquete instalable/mantenido vía pip para este "
            "método (solo código de investigación suelto sin empaquetar). Usa 'pca', 'tsne', 'umap', "
            "'isomap' o 'ltsa' en su lugar."
        )

    raster_train, _ = _subset_raster(raster, tbins, t0, tf)
    X_train = raster_train.T  # [n_muestras_train x n_neuronas]
    X_all = raster.T          # [n_muestras_total x n_neuronas]

    info = {}

    if method == "pca":
        model = PCA(n_components=ndims).fit(X_train)
        projection = model.transform(X_all)
        info["explained_variance_ratio"] = model.explained_variance_ratio_

    elif method == "tsne":
        if t0 is not None or tf is not None:
            print("        Aviso: t-SNE no soporta proyectar datos nuevos tras ajustar; "
                  "se ignoran --pca_t0/--pca_tf y se ajusta sobre el registro completo.")
        tsne_method = "barnes_hut" if ndims <= 3 else "exact"
        if tsne_method == "exact":
            print("        Aviso: t-SNE con ndims>3 usa el método 'exact' (más lento). "
                  "Considera --ndims 3 o menos si tu grabación es larga.")
        model = TSNE(n_components=ndims, perplexity=perplexity, method=tsne_method,
                     random_state=random_state, init="pca", n_jobs=nj)
        projection = model.fit_transform(X_all)  # ajusta y proyecta a la vez (sin out-of-sample)

    elif method == "umap":
        try:
            import umap
        except ImportError:
            raise ImportError(
                "El método 'umap' requiere el paquete 'umap-learn', que no está instalado. "
                "Instálalo con: pip install umap-learn"
            )
        if umap_parallel:
            print("        Aviso: UMAP en paralelo -> no reproducible (cada corrida da una proyección distinta).")
            model = umap.UMAP(n_components=ndims, n_neighbors=n_neighbors, n_jobs=nj).fit(X_train)
        else:
            model = umap.UMAP(n_components=ndims, n_neighbors=n_neighbors, random_state=random_state).fit(X_train)
        projection = model.transform(X_all)

    elif method == "isomap":
        model = Isomap(n_components=ndims, n_neighbors=n_neighbors, n_jobs=nj).fit(X_train)
        projection = model.transform(X_all)

    elif method == "ltsa":
        model = LocallyLinearEmbedding(n_components=ndims, n_neighbors=n_neighbors, n_jobs=nj,
                                        method="ltsa", random_state=random_state).fit(X_train)
        projection = model.transform(X_all)

    return projection, model, info
