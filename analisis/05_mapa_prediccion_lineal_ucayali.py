"""
05 – Mapa de predicción lineal para Ucayali (2026-2027).

Este script:
- Ajusta una regresión lineal por distrito usando la serie 2001-2025.
- Predice la pérdida esperada para 2026 y 2027.
- Genera un mapa coroplético de Ucayali con el nombre de cada distrito en el polígono.
- Guarda una imagen única con dos paneles: predicción 2026 y predicción 2027.

Salida:
- outputs/mapa_prediccion_lineal_ucayali_2026_2027.png
- outputs/prediccion_lineal_ucayali_2026_2027.csv
"""
from pathlib import Path
import importlib.util
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from unicodedata import normalize


def _importar(nombre_archivo: str):
    ruta = Path(__file__).resolve().parent / nombre_archivo
    spec = importlib.util.spec_from_file_location("_modulo", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


_carga = _importar("01_carga_eda.py")
cargar_distritos = _carga.cargar_distritos
ANIOS = _carga.ANIOS

BASE = Path(__file__).resolve().parent.parent
GEO = BASE / "data" / "peru_distritos.geojson"
OUTPUTS = BASE / "outputs"
OUTPUTS.mkdir(exist_ok=True)

ANIOS_INT = np.array([int(a) for a in ANIOS]).reshape(-1, 1)
AÑOS_OBJETIVO = [2026, 2027]


def normalizar(texto: str) -> str:
    return normalize("NFD", str(texto)).encode("ascii", "ignore").decode("utf-8").upper().strip()


def cargar_geodata() -> gpd.GeoDataFrame:
    if not GEO.exists():
        raise FileNotFoundError(
            f"No se encontró {GEO}. Ejecuta primero analisis/00_setup_geodata.py"
        )
    gdf = gpd.read_file(GEO)
    gdf["DPTO_NORM"] = gdf["NAME_1"].apply(normalizar)
    gdf["DIST_NORM"] = gdf["NAME_3"].apply(normalizar)
    return gdf


def predecir_por_distrito(df_ucayali: pd.DataFrame) -> pd.DataFrame:
    resultados = []

    for _, fila in df_ucayali.iterrows():
        y = fila[ANIOS].astype(float).values
        modelo = LinearRegression()
        modelo.fit(ANIOS_INT, y)

        pred_2026, pred_2027 = modelo.predict(np.array([[2026], [2027]])).tolist()
        resultados.append({
            "DEPARTAMENTO": fila["DEPARTAMENTO"],
            "PROVINCIA": fila["PROVINCIA"],
            "DISTRITO": fila["DISTRITO"],
            "UBIGEO": fila["UBIGEO"],
            "PRED_2026": max(float(pred_2026), 0.0),
            "PRED_2027": max(float(pred_2027), 0.0),
            "PENDIENTE": float(modelo.coef_[0]),
            "R2": float(modelo.score(ANIOS_INT, y)),
        })

    return pd.DataFrame(resultados)


def unir_geometria(gdf: gpd.GeoDataFrame, pred: pd.DataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    pred = pred.copy()
    gdf["DPTO_NORM"] = gdf["NAME_1"].apply(normalizar)
    gdf["DIST_NORM"] = gdf["NAME_3"].apply(normalizar)
    pred["DPTO_NORM"] = pred["DEPARTAMENTO"].apply(normalizar)
    pred["DIST_NORM"] = pred["DISTRITO"].apply(normalizar)

    ucayali_geo = gdf[gdf["DPTO_NORM"] == "UCAYALI"].copy()
    unido = ucayali_geo.merge(pred, on=["DPTO_NORM", "DIST_NORM"], how="left")
    return unido


def dibujar_mapa(unido: gpd.GeoDataFrame) -> None:
    # Para una etiqueta legible, usamos el punto interior de cada polígono.
    unido = unido.copy()
    unido["label_point"] = unido.geometry.representative_point()

    vmin = float(np.nanmin([unido["PRED_2026"].min(), unido["PRED_2027"].min()]))
    vmax = float(np.nanmax([unido["PRED_2026"].max(), unido["PRED_2027"].max()]))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        vmin, vmax = 0.0, 1.0
    if vmin == vmax:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(1, 2, figsize=(18, 11))
    cmap = "OrRd"

    for ax, anio, columna in zip(axes, AÑOS_OBJETIVO, ["PRED_2026", "PRED_2027"]):
        unido.plot(
            column=columna,
            cmap=cmap,
            linewidth=0.6,
            edgecolor="0.35",
            legend=False,
            ax=ax,
            vmin=vmin,
            vmax=vmax,
            missing_kwds={"color": "#d9d9d9", "label": "Sin datos"},
        )

        # Etiquetas con nombre del distrito sobre cada polígono
        for _, row in unido.iterrows():
            if row.geometry is None or row.geometry.is_empty:
                continue
            point = row["label_point"]
            etiqueta = row.get("DISTRITO")
            if pd.isna(etiqueta) or not str(etiqueta).strip():
                etiqueta = row.get("NAME_3")
            etiqueta = str(etiqueta).strip()
            ax.annotate(
                text=etiqueta,
                xy=(point.x, point.y),
                ha="center",
                va="center",
                fontsize=7.5,
                color="black",
                weight="bold",
                path_effects=[pe.withStroke(linewidth=2.8, foreground="white")],
            )

        ax.set_title(f"Ucayali – Predicción lineal de áreas afectadas\nAño {anio}", fontsize=14, fontweight="bold")
        ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=cmap)
    sm.set_array([])
    sm.set_clim(vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    cbar.set_label("Hectáreas afectadas estimadas")

    fig.suptitle(
        "Ucayali – Zonas afectadas estimadas por regresión lineal (2026-2027)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    ruta = OUTPUTS / "mapa_prediccion_lineal_ucayali_2026_2027.png"
    fig.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Mapa guardado: {ruta.name}")


def main() -> None:
    print("Cargando datos...")
    df = cargar_distritos()
    df_ucayali = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"].copy()
    print(f"Distritos de Ucayali encontrados: {len(df_ucayali)}")

    print("Calculando predicciones por distrito...")
    pred = predecir_por_distrito(df_ucayali)
    pred_csv = OUTPUTS / "prediccion_lineal_ucayali_2026_2027.csv"
    pred.to_csv(pred_csv, index=False, encoding="utf-8-sig")
    print(f"Tabla exportada: {pred_csv.name}")

    print("Cargando geometría...")
    gdf = cargar_geodata()

    print("Uniendo geometría con predicciones...")
    unido = unir_geometria(gdf, pred)
    print(f"Distritos con geometría unida: {len(unido)}")

    print("Generando mapa...")
    dibujar_mapa(unido)
    print("Listo. Imagen en outputs/")


if __name__ == "__main__":
    main()
