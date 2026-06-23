"""
04 – Mapas GeoPandas con alertas de deforestación en Ucayali.

Requiere: data/peru_distritos.geojson (ejecutar 00_setup_geodata.py primero)

Genera 3 mapas PNG en outputs/:
  - mapa_ucayali_perdida_total.png     (coropleta de pérdida acumulada)
  - mapa_ucayali_perdida_reciente.png  (pérdida 2020-2025)
  - mapa_ucayali_riesgo_rf.png         (clasificación de riesgo del modelo RF)
"""
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import geopandas as gpd
from unicodedata import normalize

import importlib.util

def _importar(nombre_archivo: str):
    ruta = Path(__file__).resolve().parent / nombre_archivo
    spec = importlib.util.spec_from_file_location("_modulo", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo

_carga    = _importar("01_carga_eda.py")
_modelos  = _importar("03_modelos.py")
cargar_distritos   = _carga.cargar_distritos
ANIOS              = _carga.ANIOS
COL_BOSQUE_HOY     = _carga.COL_BOSQUE_HOY
construir_features = _modelos.construir_features
_etiqueta_riesgo   = _modelos._etiqueta_riesgo

BASE   = Path(__file__).resolve().parent.parent
GEO    = BASE / "data" / "peru_distritos.geojson"
OUTPUTS = BASE / "outputs"
OUTPUTS.mkdir(exist_ok=True)


def normalizar(texto: str) -> str:
    """Elimina tildes y pasa a mayúsculas para comparación."""
    return normalize("NFD", str(texto)).encode("ascii", "ignore").decode("utf-8").upper().strip()


def cargar_geodata() -> gpd.GeoDataFrame:
    if not GEO.exists():
        raise FileNotFoundError(
            f"No se encontró {GEO}\n"
            "Ejecuta primero:  analisis/00_setup_geodata.py"
        )
    gdf = gpd.read_file(GEO)
    # GADM columnas: NAME_1=Departamento, NAME_2=Provincia, NAME_3=Distrito
    gdf["DPTO_NORM"] = gdf["NAME_1"].apply(normalizar)
    gdf["DIST_NORM"] = gdf["NAME_3"].apply(normalizar)
    return gdf


def join_ucayali(df: pd.DataFrame, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    df = df.copy()
    df["DPTO_NORM"] = df["DEPARTAMENTO"].apply(normalizar)
    df["DIST_NORM"] = df["DISTRITO"].apply(normalizar)

    ucayali_gdf = gdf[gdf["DPTO_NORM"] == "UCAYALI"].copy()
    ucayali_df  = df[df["DPTO_NORM"] == "UCAYALI"].copy()

    merged = ucayali_gdf.merge(
        ucayali_df[["DIST_NORM", "TOTAL_PERDIDA", COL_BOSQUE_HOY,
                    "RIESGO"] + [str(a) for a in range(2020, 2026)]],
        on="DIST_NORM",
        how="left",
    )
    merged["PERDIDA_RECIENTE"] = merged[[str(a) for a in range(2020, 2026)]].sum(axis=1)
    return merged


def anotar_provincias(ax, gdf_ucayali: gpd.GeoDataFrame) -> None:
    provincias = gdf_ucayali[["NAME_2", "geometry"]].dropna(subset=["NAME_2"]).dissolve(by="NAME_2")

    for nombre, fila in provincias.iterrows():
        punto = fila.geometry.representative_point()
        ax.annotate(
            text=str(nombre).title(),
            xy=(punto.x, punto.y),
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.65),
        )


# ─────────────────────────────────────────────────────────────
# Mapa 1 – Coropleta pérdida total 2001-2025
# ─────────────────────────────────────────────────────────────
def mapa_perdida_total(gdf_ucayali: gpd.GeoDataFrame) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(10, 11))
    gdf_ucayali.plot(
        column="TOTAL_PERDIDA",
        cmap="OrRd",
        linewidth=0.5,
        ax=ax,
        edgecolor="0.4",
        legend=True,
        legend_kwds={"label": "Hectáreas perdidas (2001-2025)", "shrink": 0.7},
        missing_kwds={"color": "#d3d3d3", "label": "Sin datos"},
    )
    anotar_provincias(ax, gdf_ucayali)
    ax.set_title("Ucayali – Hotspots de deforestación por distrito\n(Pérdida acumulada 2001-2025)",
                 fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    ruta = OUTPUTS / "mapa_ucayali_perdida_total.png"
    fig.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Mapa guardado: {ruta.name}")


# ─────────────────────────────────────────────────────────────
# Mapa 2 – Pérdida reciente 2020-2025 (alertas tempranas)
# ─────────────────────────────────────────────────────────────
def mapa_perdida_reciente(gdf_ucayali: gpd.GeoDataFrame) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(10, 11))
    gdf_ucayali.plot(
        column="PERDIDA_RECIENTE",
        cmap="YlOrRd",
        linewidth=0.5,
        ax=ax,
        edgecolor="0.4",
        legend=True,
        legend_kwds={"label": "Hectáreas perdidas (2020-2025)", "shrink": 0.7},
        missing_kwds={"color": "#d3d3d3", "label": "Sin datos"},
    )
    anotar_provincias(ax, gdf_ucayali)
    ax.set_title("Ucayali – Alerta temprana de deforestación\n(Pérdida reciente 2020-2025)",
                 fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    ruta = OUTPUTS / "mapa_ucayali_perdida_reciente.png"
    fig.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Mapa guardado: {ruta.name}")


# ─────────────────────────────────────────────────────────────
# Mapa 3 – Clasificación de riesgo (RF)
# ─────────────────────────────────────────────────────────────
def mapa_riesgo(gdf_ucayali: gpd.GeoDataFrame) -> None:
    cmap_riesgo = ListedColormap(["#2a9d8f", "#f4a261", "#d62828"])
    orden = {"BAJO": 0, "MEDIO": 1, "ALTO": 2}
    gdf_ucayali = gdf_ucayali.copy()
    gdf_ucayali["RIESGO_NUM"] = gdf_ucayali["RIESGO"].map(orden)

    fig, ax = plt.subplots(1, 1, figsize=(10, 11))
    gdf_ucayali.plot(
        column="RIESGO_NUM",
        cmap=cmap_riesgo,
        linewidth=0.5,
        ax=ax,
        edgecolor="0.4",
        vmin=0, vmax=2,
        missing_kwds={"color": "#d3d3d3", "label": "Sin datos"},
    )
    anotar_provincias(ax, gdf_ucayali)
    leyenda = [
        mpatches.Patch(color="#2a9d8f", label="Bajo riesgo"),
        mpatches.Patch(color="#f4a261", label="Riesgo medio"),
        mpatches.Patch(color="#d62828", label="Alto riesgo"),
    ]
    ax.legend(handles=leyenda, loc="lower right", title="Nivel de riesgo")
    ax.set_title("Ucayali – Clasificación de riesgo de deforestación\n(Random Forest por historial 2001-2025)",
                 fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    ruta = OUTPUTS / "mapa_ucayali_riesgo_rf.png"
    fig.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Mapa guardado: {ruta.name}")


if __name__ == "__main__":
    print("Cargando datos...")
    df = cargar_distritos()

    # Añadir columna RIESGO (misma lógica que en 03_modelos)
    ucayali_df = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"].copy()
    totales = ucayali_df[ANIOS].sum(axis=1)
    q33, q66 = totales.quantile(0.33), totales.quantile(0.66)
    df.loc[df["DEPARTAMENTO"].str.upper() == "UCAYALI", "RIESGO"] = totales.apply(
        lambda v: "ALTO" if v >= q66 else ("MEDIO" if v >= q33 else "BAJO")
    )

    print("Cargando GeoJSON...")
    try:
        gdf = cargar_geodata()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        raise SystemExit(1)

    print("Uniendo datos y geometría...")
    gdf_ucayali = join_ucayali(df, gdf)
    print(f"  Distritos de Ucayali con geometría: {len(gdf_ucayali)}")

    print("\nGenerando mapas...\n")
    mapa_perdida_total(gdf_ucayali)
    mapa_perdida_reciente(gdf_ucayali)
    mapa_riesgo(gdf_ucayali)
    print("\nListo. Mapas en outputs/")
