"""
02 – Visualizaciones: Ucayali + comparativas departamentales.
Genera 4 gráficos PNG en outputs/:
  - bosque_inicial_vs_remanente.png
  - perdida_anual_ucayali.png
  - top5_deptos_vs_ucayali.png
  - top10_distritos_ucayali.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Sin ventana gráfica
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
import sys
import importlib.util

def _importar(nombre_archivo: str):
    ruta = Path(__file__).resolve().parent / nombre_archivo
    spec = importlib.util.spec_from_file_location("_modulo", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo

_carga = _importar("01_carga_eda.py")
cargar_distritos    = _carga.cargar_distritos
cargar_departamentos = _carga.cargar_departamentos
ANIOS          = _carga.ANIOS
COL_BOSQUE_HOY = _carga.COL_BOSQUE_HOY
COL_NO_BOSQUE  = _carga.COL_NO_BOSQUE

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
OUTPUTS.mkdir(exist_ok=True)

UCAYALI_CODIGO = "25"
PALETTE = sns.color_palette("OrRd", 8)
sns.set_theme(style="whitegrid", font_scale=1.1)


def fmt_ha(x, _):
    """Formatea eje Y como miles de ha."""
    return f"{x/1000:.0f}k"


# ─────────────────────────────────────────────────────────────
# Gráfico 1 – Contexto: Bosque inicial 2001 vs Remanente 2025
# ─────────────────────────────────────────────────────────────
def grafico_bosque_inicial_vs_remanente(df: pd.DataFrame) -> None:
    ucayali = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"]
    total_inicial  = ucayali["BOSQUE_INICIAL_2001"].sum()
    total_remanente = ucayali[COL_BOSQUE_HOY].sum()
    total_perdido  = ucayali["TOTAL_PERDIDA"].sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    barras = ax.bar(
        ["Bosque Inicial\n(2001)", "Bosque Remanente\n(2025)"],
        [total_inicial, total_remanente],
        color=["#2d6a4f", "#d62828"],
        width=0.5,
        edgecolor="white",
    )
    ax.bar_label(barras, labels=[f"{v/1e6:.2f} M ha" for v in [total_inicial, total_remanente]],
                 padding=5, fontsize=11, fontweight="bold")
    ax.set_title("Ucayali – Bosque húmedo amazónico\nInicial (2001) vs Remanente (2025)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Hectáreas (ha)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_ha))
    ax.annotate(f"Pérdida acumulada 2001-2025:\n{total_perdido:,.0f} ha",
                xy=(0.98, 0.85), xycoords="axes fraction",
                ha="right", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", fc="#ffeeba", ec="#d4a017"))
    plt.tight_layout()
    ruta = OUTPUTS / "bosque_inicial_vs_remanente.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"Guardado: {ruta.name}")


# ─────────────────────────────────────────────────────────────
# Gráfico 2 – Serie temporal anual de pérdida – Ucayali
# ─────────────────────────────────────────────────────────────
def grafico_serie_temporal_ucayali(df: pd.DataFrame) -> None:
    ucayali = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"]
    serie = ucayali[ANIOS].sum().reset_index()
    serie.columns = ["Año", "Perdida_ha"]
    serie["Año"] = serie["Año"].astype(int)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(serie["Año"], serie["Perdida_ha"], alpha=0.25, color="#d62828")
    ax.plot(serie["Año"], serie["Perdida_ha"], color="#d62828", linewidth=2.2, marker="o", markersize=5)
    ax.set_title("Ucayali – Pérdida anual de bosque húmedo (2001-2025)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Año")
    ax.set_ylabel("Hectáreas perdidas (ha)")
    ax.set_xticks(serie["Año"])
    ax.tick_params(axis="x", rotation=45)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_ha))
    plt.tight_layout()
    ruta = OUTPUTS / "perdida_anual_ucayali.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"Guardado: {ruta.name}")


# ─────────────────────────────────────────────────────────────
# Gráfico 3 – Top 5 departamentos + Ucayali (comparativa)
# ─────────────────────────────────────────────────────────────
def grafico_top5_vs_ucayali(df: pd.DataFrame) -> None:
    por_depto = (df.groupby("DEPARTAMENTO")["TOTAL_PERDIDA"]
                   .sum()
                   .sort_values(ascending=False))
    top5 = por_depto.head(5).index.tolist()
    if "Ucayali" not in top5 and "UCAYALI" not in [d.upper() for d in top5]:
        nombre_ucayali = next((d for d in por_depto.index if d.upper() == "UCAYALI"), None)
        if nombre_ucayali:
            top5 = list(por_depto.head(5).index) + [nombre_ucayali]
    valores = por_depto[top5]

    colores = ["#d62828" if d.upper() == "UCAYALI" else "#457b9d" for d in valores.index]
    fig, ax = plt.subplots(figsize=(10, 5))
    barras = ax.barh(valores.index[::-1], valores.values[::-1], color=colores[::-1], edgecolor="white")
    ax.bar_label(barras, labels=[f"{v/1000:.1f}k ha" for v in valores.values[::-1]],
                 padding=5, fontsize=9)
    ax.set_title("Top departamentos por pérdida de bosque (2001-2025)\nUcayali destacado en rojo",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Hectáreas perdidas")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_ha))
    plt.tight_layout()
    ruta = OUTPUTS / "top5_deptos_vs_ucayali.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"Guardado: {ruta.name}")


# ─────────────────────────────────────────────────────────────
# Gráfico 4 – Top 10 distritos de Ucayali
# ─────────────────────────────────────────────────────────────
def grafico_top10_distritos_ucayali(df: pd.DataFrame) -> None:
    ucayali = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"]
    top10 = ucayali.nlargest(10, "TOTAL_PERDIDA")[["DISTRITO", "TOTAL_PERDIDA", COL_BOSQUE_HOY]]

    fig, ax = plt.subplots(figsize=(10, 6))
    colores = sns.color_palette("OrRd_r", len(top10))
    barras = ax.barh(top10["DISTRITO"][::-1], top10["TOTAL_PERDIDA"][::-1],
                     color=colores, edgecolor="white")
    ax.bar_label(barras, labels=[f"{v:,.0f} ha" for v in top10["TOTAL_PERDIDA"][::-1]],
                 padding=5, fontsize=9)
    ax.set_title("Ucayali – Top 10 distritos con mayor pérdida de bosque (2001-2025)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Hectáreas perdidas")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_ha))
    plt.tight_layout()
    ruta = OUTPUTS / "top10_distritos_ucayali.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"Guardado: {ruta.name}")


if __name__ == "__main__":
    df = cargar_distritos()
    print("Generando visualizaciones...\n")
    grafico_bosque_inicial_vs_remanente(df)
    grafico_serie_temporal_ucayali(df)
    grafico_top5_vs_ucayali(df)
    grafico_top10_distritos_ucayali(df)
    print("\nListo. Imágenes en outputs/")
