from pathlib import Path
import csv

try:
    from openpyxl import load_workbook
except ImportError:
    load_workbook = None


base_path = Path(__file__).resolve().parent
archivos = sorted(list(base_path.glob('*.csv')) + list(base_path.glob('*.xlsx')))


FILAS_PREVIEW = 5
ANCHO_MAXIMO = 28


def normalizar_texto(valor) -> str:
    if valor is None:
        return ''
    texto = str(valor).replace('\n', ' ').strip()
    return texto


def recortar_texto(texto: str, ancho: int) -> str:
    if len(texto) <= ancho:
        return texto
    if ancho <= 3:
        return texto[:ancho]
    return texto[: ancho - 3] + '...'


def imprimir_tabla(titulo: str, encabezados, filas) -> None:
    encabezados = [normalizar_texto(valor) for valor in encabezados]
    filas = [list(fila) for fila in filas]
    ancho_columnas = [len(encabezado) for encabezado in encabezados]

    for fila in filas:
        for indice, valor in enumerate(fila):
            texto = normalizar_texto(valor)
            if indice >= len(ancho_columnas):
                ancho_columnas.append(len(texto))
            else:
                ancho_columnas[indice] = max(ancho_columnas[indice], len(texto))

    ancho_columnas = [min(ancho, ANCHO_MAXIMO) for ancho in ancho_columnas]

    def formatear_fila(fila) -> str:
        celdas = []
        for indice, ancho in enumerate(ancho_columnas):
            valor = fila[indice] if indice < len(fila) else ''
            texto = recortar_texto(normalizar_texto(valor), ancho)
            celdas.append(texto.ljust(ancho))
        return '| ' + ' | '.join(celdas) + ' |'

    print(f'\nArchivo: {titulo}')
    print(formatear_fila(encabezados))
    print('|-' + '-|-'.join('-' * ancho for ancho in ancho_columnas) + '-|')
    for fila in filas:
        print(formatear_fila(fila))


def combinar_encabezados(filas_encabezado) -> list[str]:
    columnas = max((len(fila) for fila in filas_encabezado), default=0)
    encabezados = []
    for indice in range(columnas):
        partes = []
        for fila in filas_encabezado:
            if indice < len(fila):
                valor = normalizar_texto(fila[indice])
                if valor:
                    partes.append(valor)
        encabezado = ' / '.join(partes).strip()
        encabezados.append(encabezado or f'Columna {indice + 1}')
    return encabezados


def imprimir_cabecera_csv(ruta_archivo: Path) -> None:
    with ruta_archivo.open('r', encoding='utf-8-sig', newline='') as archivo:
        lector = csv.reader(archivo)
        filas = list(lector)

    if not filas:
        print(f'\nArchivo: {ruta_archivo.name}')
        print('El archivo esta vacio.')
        return

    cabecera = filas[0]
    muestra = filas[1:1 + FILAS_PREVIEW]
    imprimir_tabla(ruta_archivo.name, cabecera, muestra)


def imprimir_cabecera_excel(ruta_archivo: Path) -> None:
    if load_workbook is None:
        print(f"\nArchivo: {ruta_archivo.name}")
        print('No se pudo leer el archivo Excel porque openpyxl no está instalado.')
        return

    libro = load_workbook(ruta_archivo, read_only=True, data_only=True)
    hoja = libro.active
    filas = list(hoja.iter_rows(min_row=1, max_row=15, values_only=True))

    fila_inicio = 0
    for indice, fila in enumerate(filas):
        valores = [valor for valor in fila if valor is not None]
        if len(valores) >= 2:
            fila_inicio = indice
            break

    filas_encabezado = filas[fila_inicio:fila_inicio + 3]
    encabezados = combinar_encabezados(filas_encabezado)
    filas_muestra = list(
        hoja.iter_rows(
            min_row=fila_inicio + 4,
            max_row=fila_inicio + 3 + FILAS_PREVIEW,
            values_only=True,
        )
    )

    imprimir_tabla(ruta_archivo.name, encabezados, filas_muestra)


if not archivos:
    print('No se encontraron archivos CSV o Excel en la carpeta actual.')
else:
    for archivo in archivos:
        if archivo.suffix.lower() == '.csv':
            imprimir_cabecera_csv(archivo)
        else:
            imprimir_cabecera_excel(archivo)
