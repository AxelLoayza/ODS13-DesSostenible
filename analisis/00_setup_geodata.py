"""
Descarga el archivo GeoJSON de límites distritales del Perú desde GADM 4.1.
Solo necesita ejecutarse una vez. Guarda el archivo en data/peru_distritos.geojson
"""
from pathlib import Path
import zipfile
import io
import requests

URL_GADM = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_PER_3.json.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DESTINO = DATA_DIR / "peru_distritos.geojson"


def descargar_geojson() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    if DESTINO.exists():
        print(f"El archivo ya existe: {DESTINO}")
        return

    print("Descargando límites distritales del Perú (GADM 4.1)...")
    print(f"Fuente: {URL_GADM}")

    respuesta = requests.get(URL_GADM, stream=True, timeout=120)
    respuesta.raise_for_status()

    total = int(respuesta.headers.get("content-length", 0))
    descargado = 0
    bloques = []

    for bloque in respuesta.iter_content(chunk_size=1024 * 256):
        bloques.append(bloque)
        descargado += len(bloque)
        if total:
            pct = descargado / total * 100
            print(f"\r  {pct:.1f}%  ({descargado // 1024 // 1024} MB)", end="", flush=True)

    print()
    contenido = b"".join(bloques)

    with zipfile.ZipFile(io.BytesIO(contenido)) as zf:
        nombre_json = next(n for n in zf.namelist() if n.endswith(".json"))
        with zf.open(nombre_json) as origen, DESTINO.open("wb") as destino:
            destino.write(origen.read())

    print(f"Guardado en: {DESTINO}")


if __name__ == "__main__":
    descargar_geojson()
