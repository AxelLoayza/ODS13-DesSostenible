"""
01 – Carga, limpieza y exploración del dataset de distritos.
Imprime info general y genera tablas de resumen.
"""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
CSV_DISTRITOS = BASE / "Bosques_perdida_distritos - Distritos_2025.csv"
CSV_DEPTOS    = BASE / "Bosques_perdida_departamentos - Bosque_Pérdida_2025.csv"

ANIOS = [str(a) for a in range(2001, 2026)]
COL_NO_BOSQUE  = "NO BOSQUE AL 2001- ha"
COL_BOSQUE_HOY = "BOSQUE AL 2025- ha"


def cargar_distritos() -> pd.DataFrame:
    df = pd.read_csv(
        CSV_DISTRITOS,
        thousands=".",
        decimal=",",
        dtype={"UBIGEO": str},
    )
    df["UBIGEO"] = df["UBIGEO"].str.zfill(6)
    df[ANIOS] = df[ANIOS].apply(pd.to_numeric, errors="coerce")
    df[COL_NO_BOSQUE]  = pd.to_numeric(df[COL_NO_BOSQUE],  errors="coerce")
    df[COL_BOSQUE_HOY] = pd.to_numeric(df[COL_BOSQUE_HOY], errors="coerce")
    df["TOTAL_PERDIDA"] = df[ANIOS].sum(axis=1)
    df["BOSQUE_INICIAL_2001"] = df[COL_NO_BOSQUE] + df[COL_BOSQUE_HOY] + df["TOTAL_PERDIDA"]
    return df


def cargar_departamentos() -> pd.DataFrame:
    df = pd.read_csv(CSV_DEPTOS, thousands=".", decimal=",")
    df.columns = df.columns.str.strip()
    return df


if __name__ == "__main__":
    df = cargar_distritos()
    print(f"\n{'='*60}")
    print(f"Dataset distritos: {df.shape[0]} filas, {df.shape[1]} columnas")
    print(f"{'='*60}")
    print("\nColumnas disponibles:")
    print(list(df.columns))

    print("\n--- Primeras 5 filas ---")
    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)
    print(df[["DEPARTAMENTO", "PROVINCIA", "DISTRITO", "UBIGEO",
              COL_NO_BOSQUE, COL_BOSQUE_HOY, "TOTAL_PERDIDA"]].head())

    print("\n--- Estadísticas generales (pérdida total por ha) ---")
    print(df["TOTAL_PERDIDA"].describe().round(2))

    print("\n--- Top 10 distritos con mayor pérdida total ---")
    top = (df.nlargest(10, "TOTAL_PERDIDA")
             [["DEPARTAMENTO", "DISTRITO", "TOTAL_PERDIDA", COL_BOSQUE_HOY]]
             .reset_index(drop=True))
    print(top.to_string())

    print("\n--- Pérdida total por departamento ---")
    por_depto = (df.groupby("DEPARTAMENTO")["TOTAL_PERDIDA"]
                   .sum()
                   .sort_values(ascending=False)
                   .head(10)
                   .round(2))
    print(por_depto.to_string())

    print("\nUcayali en el dataset:")
    ucayali = df[df["DEPARTAMENTO"].str.upper() == "UCAYALI"]
    print(f"  {len(ucayali)} distritos")
    print(f"  Pérdida total: {ucayali['TOTAL_PERDIDA'].sum():,.2f} ha")
    print(f"  Bosque restante 2025: {ucayali[COL_BOSQUE_HOY].sum():,.2f} ha")
