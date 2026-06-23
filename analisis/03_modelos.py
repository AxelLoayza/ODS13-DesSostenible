"""
03 – Modelos predictivos.

Modelo A – Regresión Lineal por distrito de Ucayali:
  - Variable X: año (2001-2025)
  - Variable Y: pérdida anual en ha
  - Predicción para 2026 y 2027
  - Genera gráfico de recta con intervalo de confianza

Modelo B – Random Forest para clasificación de riesgo:
  - Features: estadísticas históricas de pérdida por distrito
  - Target: riesgo ALTO / MEDIO / BAJO (por percentiles)
  - Muestra importancia de features y predicción 2026-2027
"""
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

import importlib.util

def _importar(nombre_archivo: str):
    ruta = Path(__file__).resolve().parent / nombre_archivo
    spec = importlib.util.spec_from_file_location("_modulo", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo

_carga = _importar("01_carga_eda.py")
cargar_distritos = _carga.cargar_distritos
ANIOS          = _carga.ANIOS
COL_BOSQUE_HOY = _carga.COL_BOSQUE_HOY

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
OUTPUTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)

ANIOS_INT = list(range(2001, 2026))


# ══════════════════════════════════════════════════════════════
# MODELO A – REGRESIÓN LINEAL
# ══════════════════════════════════════════════════════════════

def regresion_lineal_ucayali(df: pd.DataFrame) -> None:
    ucayali = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"]
    serie = ucayali[ANIOS].sum()
    X = np.array(ANIOS_INT).reshape(-1, 1)
    y = serie.values

    modelo = LinearRegression()
    modelo.fit(X, y)

    anios_pred = np.array([2026, 2027]).reshape(-1, 1)
    pred_2026, pred_2027 = modelo.predict(anios_pred)
    r2 = modelo.score(X, y)
    pendiente = modelo.coef_[0]

    # Recta extendida hasta 2027
    x_linea = np.array(ANIOS_INT + [2026, 2027]).reshape(-1, 1)
    y_linea = modelo.predict(x_linea)

    # Intervalo de confianza simplificado (± 1 std de residuos)
    residuos = y - modelo.predict(X)
    std_res = residuos.std()

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.scatter(ANIOS_INT, y, color="#d62828", zorder=5, s=50, label="Dato real")
    ax.plot(x_linea.flatten(), y_linea, color="#1d3557", linewidth=2, label="Regresión lineal")
    ax.fill_between(x_linea.flatten(),
                    y_linea - std_res, y_linea + std_res,
                    alpha=0.15, color="#1d3557", label="±1σ residuos")
    # Marcar predicciones
    for anio, pred in [(2026, pred_2026), (2027, pred_2027)]:
        ax.axvline(anio, linestyle="--", color="#457b9d", alpha=0.6, linewidth=1)
        ax.annotate(f"{anio}: {pred:,.0f} ha",
                    xy=(anio, pred), xytext=(anio + 0.2, pred + std_res * 0.5),
                    fontsize=9, color="#1d3557",
                    arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1))

    ax.set_title(f"Ucayali – Regresión lineal: pérdida anual de bosque\n"
                 f"Pendiente = {pendiente:+.1f} ha/año  |  R² = {r2:.3f}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Año")
    ax.set_ylabel("Hectáreas perdidas (ha)")
    ax.set_xticks(ANIOS_INT + [2026, 2027])
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.1f}k"))
    plt.tight_layout()
    ruta = OUTPUTS / "regresion_lineal_ucayali.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"Regresión lineal guardada: {ruta.name}")
    print(f"  Pendiente  : {pendiente:+.2f} ha/año")
    print(f"  R²         : {r2:.4f}")
    print(f"  Pred. 2026 : {pred_2026:,.0f} ha")
    print(f"  Pred. 2027 : {pred_2027:,.0f} ha")


# ══════════════════════════════════════════════════════════════
# MODELO B – RANDOM FOREST CLASIFICACIÓN DE RIESGO
# ══════════════════════════════════════════════════════════════

def _etiqueta_riesgo(serie_distrito: pd.Series, q33: float, q66: float) -> str:
    total = serie_distrito.sum()
    if total >= q66:
        return "ALTO"
    elif total >= q33:
        return "MEDIO"
    return "BAJO"


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    """Genera features estadísticas por distrito a partir del historial."""
    anios_arr = df[ANIOS]
    features = pd.DataFrame(index=df.index)
    features["perdida_media"]    = anios_arr.mean(axis=1)
    features["perdida_std"]      = anios_arr.std(axis=1)
    features["tendencia"]        = anios_arr.apply(
        lambda fila: np.polyfit(ANIOS_INT, fila.values, 1)[0], axis=1)
    features["perdida_2020_25"]  = df[[str(a) for a in range(2020, 2026)]].sum(axis=1)
    features["perdida_2001_10"]  = df[[str(a) for a in range(2001, 2011)]].sum(axis=1)
    features["bosque_remanente"] = df[COL_BOSQUE_HOY]
    return features


def random_forest_riesgo(df: pd.DataFrame) -> None:
    ucayali = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"].copy()

    if len(ucayali) < 10:
        print("Pocos distritos en Ucayali para el modelo RF; se usa todo el dataset.")
        ucayali = df.copy()

    totales = ucayali[ANIOS].sum(axis=1)
    q33 = totales.quantile(0.33)
    q66 = totales.quantile(0.66)
    ucayali["RIESGO"] = totales.apply(lambda v: _etiqueta_riesgo(
        pd.Series([v]), q33, q66)).values

    X = construir_features(ucayali).fillna(0)
    le = LabelEncoder()
    y = le.fit_transform(ucayali["RIESGO"])

    modelo = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    scores = cross_val_score(modelo, X, y, cv=min(5, len(ucayali) // 3), scoring="accuracy")
    modelo.fit(X, y)

    predicciones = le.inverse_transform(modelo.predict(X))
    ucayali["RIESGO_PRED"] = predicciones

    print(f"\nRandom Forest – Clasificación de riesgo en Ucayali")
    print(f"  Accuracy CV: {scores.mean():.2%} ± {scores.std():.2%}")
    print("\n  Distribución de riesgo:")
    print(ucayali["RIESGO_PRED"].value_counts().to_string())
    print("\n  Reporte de clasificación:")
    print(classification_report(ucayali["RIESGO"], predicciones,
                                 target_names=le.classes_, zero_division=0))

    # Gráfico importancia de features
    importancias = pd.Series(modelo.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    colores = sns.color_palette("OrRd_r", len(importancias))
    importancias.plot(kind="barh", ax=ax, color=colores, edgecolor="white")
    ax.set_title("Random Forest – Importancia de variables\npara clasificación de riesgo en Ucayali",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Importancia (Gini)")
    plt.tight_layout()
    ruta = OUTPUTS / "rf_importancia_features.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"\nImportancia de features guardada: {ruta.name}")

    # Gráfico distribución de riesgo por distrito
    conteo = ucayali["RIESGO_PRED"].value_counts().reindex(["ALTO", "MEDIO", "BAJO"], fill_value=0)
    colores_riesgo = {"ALTO": "#d62828", "MEDIO": "#f4a261", "BAJO": "#2a9d8f"}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(conteo.index, conteo.values,
           color=[colores_riesgo[r] for r in conteo.index], edgecolor="white", width=0.5)
    for i, (cat, val) in enumerate(conteo.items()):
        ax.text(i, val + 0.3, str(val), ha="center", fontsize=12, fontweight="bold")
    ax.set_title("Clasificación de riesgo de deforestación\nDistritos de Ucayali (Random Forest)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Número de distritos")
    ax.set_ylim(0, conteo.max() * 1.2)
    plt.tight_layout()
    ruta = OUTPUTS / "rf_distribucion_riesgo.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"Distribución de riesgo guardada: {ruta.name}")

    return ucayali[["DEPARTAMENTO", "PROVINCIA", "DISTRITO", "UBIGEO",
                    "TOTAL_PERDIDA", "RIESGO", "RIESGO_PRED"]]


if __name__ == "__main__":
    df = cargar_distritos()
    print("=" * 60)
    print("MODELO A – Regresión Lineal")
    print("=" * 60)
    regresion_lineal_ucayali(df)

    print("\n" + "=" * 60)
    print("MODELO B – Random Forest Clasificación de Riesgo")
    print("=" * 60)
    df_riesgo = random_forest_riesgo(df)

    ruta_csv = OUTPUTS / "ucayali_clasificacion_riesgo.csv"
    df_riesgo.to_csv(ruta_csv, index=False, encoding="utf-8-sig")
    print(f"\nTabla de riesgo exportada: {ruta_csv.name}")
