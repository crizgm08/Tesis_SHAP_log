"""Salidas descriptivas de la ENPE 2023 para revisión y redacción de tesis.

Ejecución desde Tesis_SHAP_log:
    python graficos_tesis.py

Requiere funciones_ana.py y bdresp_exp.xlsx en la misma carpeta.
No modifica el dashboard ni la base original.
"""
from __future__ import annotations

from pathlib import Path
import textwrap
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from funciones_ana import (
    PREGUNTAS_EDA,
    construir_y_p43,
    analizar_pregunta_y,
    analizar_asociacion_categorica,
    analizar_cuantitativa_y,
)

# ============================================================
# 1. CONFIGURACIÓN: modificar solo este bloque normalmente
# ============================================================
CARPETA_PROYECTO = Path(__file__).resolve().parent
RUTA_BASE = CARPETA_PROYECTO / "bdresp_exp.xlsx"
SALIDA = CARPETA_PROYECTO / "figuras_tesis"

# None = todas las preguntas del diccionario (menos P43, que se trata aparte).
# También puede usarse, por ejemplo: ["P88a", "P74a", "P41"].
PREGUNTAS_ANALIZAR = None

# Solo estas preguntas tendrán figuras comparativas en PNG.
# Ajustar según las 3–5 figuras elegidas para el cuerpo principal.
PREGUNTAS_GRAFICOS = [
    "P88a",
    "P74a",
    "P41",
    "P82d",
    "P34b",
    "CURSO"
]

# Solo estas preguntas tendrán tablas comparativas completas en PNG.
# Los CSV de todas las preguntas categóricas se guardan igualmente.
PREGUNTAS_TABLAS_PNG = [ "P88a",
    "P74a",
    "P41",
    "P82d",
    "P34b",
    "CURSO"]

# Si se desea destacar una categoría concreta en las tablas por dimensión,
# escribir su código original aquí; si no, se usa la categoría modal y se
# identifica explícitamente como tal (sin afirmar relevancia sustantiva).
CATEGORIAS_DESTACADAS = {
    # "P3": 3,
    # "P82d": 1,
}

# ============================================================
# 2. ESTILO Y UTILIDADES
# ============================================================
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def texto_corto(texto, ancho=43):
    return textwrap.fill(str(texto), width=ancho, break_long_words=False)


def nombre_archivo(texto):
    texto = unicodedata.normalize("NFKD", str(texto))
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return "".join(c if c.isalnum() or c in "_-" else "_" for c in texto)


def guardar_csv(df: pd.DataFrame, ruta: Path):
    # CSV compatible con Excel en entornos con separación por punto y coma.
    df.to_csv(ruta, sep=";", index=False, encoding="utf-8-sig")


def formato_numero(valor):
    if pd.isna(valor):
        return "—"
    return f"{int(valor):,}".replace(",", ".")


def formato_decimal(valor, decimales=2):
    if pd.isna(valor):
        return "—"
    return f"{float(valor):.{decimales}f}".replace(".", ",")


def guardar_tabla_png(datos: pd.DataFrame, ruta: Path, titulo: str,
                      nota: str = "", ancho=12, filas_maximas=24):
    """Dibuja una tabla en PNG. Tablas extensas se dividen en páginas."""
    if datos.empty:
        return
    total_paginas = (len(datos) + filas_maximas - 1) // filas_maximas
    for pagina in range(total_paginas):
        bloque = datos.iloc[pagina * filas_maximas:(pagina + 1) * filas_maximas].copy()
        altura = max(2.2, 0.43 * len(bloque) + 1.65)
        fig, ax = plt.subplots(figsize=(ancho, altura))
        ax.axis("off")
        ax.set_title(
            titulo + (f" ({pagina + 1}/{total_paginas})" if total_paginas > 1 else ""),
            loc="left", fontweight="bold", pad=12,
        )
        celdas = [[texto_corto(v, 45) for v in fila] for fila in bloque.itertuples(index=False, name=None)]
        t = ax.table(cellText=celdas, colLabels=list(bloque.columns),
                     cellLoc="center", loc="center", bbox=[0, 0.12, 1, 0.80])
        t.auto_set_font_size(False)
        t.set_fontsize(8.4)
        for (f, c), celda in t.get_celld().items():
            celda.set_edgecolor("#D8D8D8")
            celda.set_linewidth(0.5)
            if f == 0:
                celda.set_facecolor("#EDEDED")
                celda.set_text_props(weight="bold")
            elif f % 2 == 0:
                celda.set_facecolor("#F8F8F8")
        if nota:
            fig.text(0.06, 0.035, nota, fontsize=8, color="#444444", ha="left")
        destino = ruta.with_name(f"{ruta.stem}_parte_{pagina+1}{ruta.suffix}") if total_paginas > 1 else ruta
        fig.savefig(destino, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def grafico_barras(datos, columna, titulo, ruta, *, n_columna=None,
                   nota="Porcentajes muestrales sin ponderar."):
    """Barras horizontales y etiquetas; respeta el orden de las filas."""
    if datos.empty:
        return
    tabla = datos.copy()
    tabla[columna] = pd.to_numeric(tabla[columna], errors="coerce")
    tabla = tabla.dropna(subset=[columna])
    if tabla.empty:
        return
    etiquetas = [texto_corto(x, ancho=38) for x in tabla["Respuesta"]]
    valores = tabla[columna].to_numpy(dtype=float)
    altura = max(3.3, len(tabla) * 0.76 + 1.8)
    fig, ax = plt.subplots(figsize=(10, altura))
    barras = ax.barh(range(len(tabla)), valores, color="#376995", height=0.62)
    ax.set_yticks(range(len(tabla)), labels=etiquetas)
    ax.invert_yaxis()
    limite = max(10.0, max(valores) * 1.38)
    ax.set_xlim(0, limite)
    ax.set_xlabel("Porcentaje (%)")
    ax.set_title(titulo, loc="left", fontweight="bold", pad=14)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for i, barra in enumerate(barras):
        etiqueta = f"{formato_decimal(valores[i], 1)} %"
        if n_columna and n_columna in tabla.columns:
            etiqueta += f"  (n={formato_numero(tabla.iloc[i][n_columna])})"
        ax.text(barra.get_width() + limite * 0.016,
                barra.get_y() + barra.get_height() / 2,
                etiqueta, va="center", fontsize=9)
    fig.subplots_adjust(left=0.35, right=0.96, top=0.89, bottom=0.15)
    fig.text(0.35, 0.035, nota, fontsize=8, color="#555555")
    fig.savefig(ruta, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def confirmar_columnas(tabla, requeridas, pregunta):
    faltan = set(requeridas) - set(tabla.columns)
    if faltan:
        raise ValueError(f"{pregunta}: faltan columnas {sorted(faltan)}; disponibles: {list(tabla.columns)}")


def texto_p(valor):
    if pd.isna(valor):
        return "—"
    if float(valor) < 0.001:
        return "<0,001"
    return formato_decimal(valor, 4)


# ============================================================
# 3. VARIABLE RESPUESTA (NO CRUZAR P43 CON ELLA MISMA)
# ============================================================
def guardar_grafico_respuesta_p43(tabla: pd.DataFrame, ruta: Path):
    """Gráfico de P43 con frecuencias y % del total en las tres categorías."""
    datos = tabla.copy()
    if datos.empty:
        return

    # Todas las barras utilizan el MISMO denominador: total de registros.
    # La columna "% entre clasificables" se conserva en la tabla, no en
    # este gráfico, porque utiliza un denominador diferente.
    valores = pd.to_numeric(datos["% del total"], errors="coerce").fillna(0)
    etiquetas = datos["Categoría"].astype(str).tolist()
    colores = ["#8296A7", "#376995", "#C7CDD2"]

    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    barras = ax.barh(
        range(len(datos)), valores.to_numpy(dtype=float),
        color=colores[:len(datos)], height=0.56
    )
    ax.set_yticks(range(len(datos)), labels=etiquetas)
    ax.invert_yaxis()
    ax.set_xlabel("Porcentaje del total de registros (%)")
    ax.set_title(
        "P43. Consumo de marihuana en los últimos 30 días",
        loc="left", fontweight="bold", pad=15
    )
    ax.set_xlim(0, max(100.0, float(valores.max()) * 1.22))
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    for barra, porcentaje, n in zip(
        barras, valores, datos["Frecuencia"]
    ):
        ax.text(
            barra.get_width() + ax.get_xlim()[1] * 0.012,
            barra.get_y() + barra.get_height() / 2,
            f"{formato_decimal(porcentaje, 2)} %  (n={formato_numero(n)})",
            va="center", ha="left", fontsize=9
        )

    n_total = int(pd.to_numeric(datos["Frecuencia"], errors="coerce").sum())
    fig.subplots_adjust(left=0.34, right=0.97, top=0.82, bottom=0.25)
    fig.text(
        0.34, 0.115,
        f"Base: {formato_numero(n_total)} registros; porcentajes muestrales sin ponderar.",
        ha="left", fontsize=8, color="#555555"
    )
    fig.text(
        0.34, 0.065,
        "La proporción de consumo entre clasificables tiene otro denominador (ver tabla).",
        ha="left", fontsize=8, color="#555555"
    )
    fig.savefig(ruta, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def exportar_respuesta(df, y):
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    n_na = int(len(y) - n0 - n1)
    validos = n0 + n1
    tabla = pd.DataFrame({
        "Categoría": ["No consumo (Y=0)", "Consumo (Y=1)", "No clasificables"],
        "Frecuencia": [n0, n1, n_na],
        "% del total": [100 * n / len(y) if len(y) else None for n in [n0, n1, n_na]],
        "% entre clasificables": [100 * n0 / validos if validos else None,
                                     100 * n1 / validos if validos else None, None],
    })
    guardar_csv(tabla, SALIDA / "P43_respuesta.csv")
    tabla_png = tabla.copy()
    tabla_png["Frecuencia"] = tabla_png["Frecuencia"].map(formato_numero)
    for c in ["% del total", "% entre clasificables"]:
        tabla_png[c] = tabla_png[c].map(lambda v: formato_decimal(v) + " %" if pd.notna(v) else "—")
    guardar_tabla_png(tabla_png, SALIDA / "P43_respuesta.png",
                      "Variable respuesta: consumo en los últimos 30 días",
                      "Porcentajes sin ponderar. Los no clasificables no integran el denominador de consumo.")
    guardar_grafico_respuesta_p43(tabla, SALIDA / "P43_respuesta_grafico.png")
    original = df["P43"].value_counts(dropna=False).rename_axis("Código P43").reset_index(name="Frecuencia")
    guardar_csv(original, SALIDA / "P43_codigos_originales.csv")
    return tabla


# ============================================================
# 4. RECORRIDO POR PREGUNTAS
# ============================================================
def procesar_categorica(df, y, pregunta, config, hacer_grafico, hacer_tabla):
    resultado = analizar_pregunta_y(df=df, pregunta=pregunta, y=y)
    frec = resultado["frecuencias"].copy()
    cruce = resultado["tabla_y"].copy()
    confirmar_columnas(frec, ["Respuesta", "Porcentaje"], pregunta)
    confirmar_columnas(cruce, ["Código", "Respuesta", "Y=0", "Y=1", "Total", "% consumo"], pregunta)

    guardar_csv(frec, SALIDA / f"{pregunta}_frecuencias.csv")
    guardar_csv(cruce, SALIDA / f"{pregunta}_consumo.csv")

    if hacer_grafico:
        grafico_barras(frec, "Porcentaje", f"{pregunta}. Distribución de respuestas",
                       SALIDA / f"{pregunta}_distribucion.png",
                       nota="Distribución entre respuestas válidas de la pregunta; datos sin ponderar.")
        grafico_barras(cruce, "% consumo", f"{pregunta}. Consumo según categoría",
                       SALIDA / f"{pregunta}_consumo.png", n_columna="Total",
                       nota="Porcentaje Y=1 entre quienes tienen X e Y clasificables; n por categoría.")

    if hacer_tabla:
        mostrar = cruce[["Código", "Respuesta", "Y=0", "Y=1", "Total", "% consumo"]].copy()
        for c in ["Y=0", "Y=1", "Total"]:
            mostrar[c] = mostrar[c].map(formato_numero)
        mostrar["% consumo"] = mostrar["% consumo"].map(lambda v: formato_decimal(v) + " %")
        guardar_tabla_png(mostrar, SALIDA / f"{pregunta}_consumo_tabla.png",
                          f"{pregunta}. Consumo según respuesta",
                          "n: observaciones con X e Y clasificables. Porcentajes sin ponderar.")

    # Tabla resumida por dimensión: categoría más frecuente o código configurado.
    # No interpretamos automáticamente la moda como el indicador más relevante.
    if "Frecuencia" in frec.columns and "Respuesta" in frec.columns and not frec.empty:
        if pregunta in CATEGORIAS_DESTACADAS and "Código" in frec.columns:
            elegido = frec.loc[frec["Código"].astype(str) == str(CATEGORIAS_DESTACADAS[pregunta])]
            if elegido.empty:
                raise ValueError(f"{pregunta}: categoría destacada no encontrada en tabla de frecuencias")
            fila = elegido.iloc[0]
            criterio = "Categoría seleccionada"
        else:
            fila = frec.loc[pd.to_numeric(frec["Frecuencia"], errors="coerce").idxmax()]
            criterio = "Categoría más frecuente"
        sintesis = {
            "Dimensión": config.get("dimension", "Sin dimensión"),
            "Pregunta": pregunta,
            "Indicador": str(fila["Respuesta"]),
            "Criterio": criterio,
            "n categoría": fila["Frecuencia"],
            "% pregunta": fila["Porcentaje"],
            "n válido pregunta": pd.to_numeric(frec["Frecuencia"], errors="coerce").sum(),
        }
    else:
        sintesis = None

    asociacion = analizar_asociacion_categorica(cruce)
    fila_test = {
        "Dimensión": config.get("dimension", "Sin dimensión"),
        "Pregunta": pregunta,
        "Tipo": config.get("tipo", ""),
        "Prueba": "Chi-cuadrado de Pearson",
        "n": None,
        "Estadístico": None,
        "gl": None,
        "p": None,
        "V de Cramér": None,
        "r biserial": None,
        "r punto-biserial": None,
        "Esperadas <5": None,
        "Esperada mínima": None,
        "Estado": "",
    }
    if asociacion["calculable"]:
        fila_test.update({
            "n": asociacion["n"],
            "Estadístico": asociacion["chi2"],
            "gl": asociacion["grados_libertad"],
            "p": asociacion["p_valor"],
            "V de Cramér": asociacion["v_cramer"],
            "Esperadas <5": asociacion["celdas_esperadas_bajas"],
            "Esperada mínima": asociacion["min_esperada"],
            "Estado": "Revisar esperadas" if asociacion["celdas_esperadas_bajas"] > 0 else "Calculado",
        })
    else:
        fila_test["Estado"] = "No calculable: " + str(asociacion["motivo"])
    return fila_test, sintesis


def procesar_cuantitativa(df, y, pregunta, config):
    resultado = analizar_cuantitativa_y(
        df=df, pregunta=pregunta, y=y, configuracion=config
    )
    resumen = resultado["tabla_resumen"].copy()
    guardar_csv(resumen, SALIDA / f"{pregunta}_resumen_cuantitativo.csv")
    fila = {
        "Dimensión": config.get("dimension", "Sin dimensión"),
        "Pregunta": pregunta,
        "Tipo": "cuantitativa",
        "Prueba": "U de Mann-Whitney",
        "n": None,
        "Estadístico": None,
        "gl": None,
        "p": None,
        "V de Cramér": None,
        "r biserial": None,
        "r punto-biserial": None,
        "Esperadas <5": None,
        "Esperada mínima": None,
        "Estado": "",
    }
    if resultado["calculable"]:
        fila.update({
            "n": resultado["n"],
            "Estadístico": resultado["u"],
            "p": resultado["p_valor"],
            "r biserial": resultado["r_biserial"],
            "r punto-biserial": resultado["r_punto_biserial"],
            "Estado": "Calculado",
        })
    else:
        fila["Estado"] = "No calculable: " + str(resultado["motivo"])
    return fila



def resumir_cuantitativa_general(df, pregunta, config):
    """Indicadores descriptivos de X sobre sus respuestas válidas, sin exigir Y válida.

    P2: media, desviación estándar, mediana y cuartiles.
    P15: porcentaje con 0 días frente a 1-30 días.
    Los rangos admitidos se recuperan de PREGUNTAS_EDA; no se inventan códigos.
    """
    if pregunta not in {"P2", "P15"}:
        return []

    original = pd.to_numeric(df[pregunta], errors="coerce")
    codigos_validos = list(config["categoria"].keys())
    x = original.loc[original.isin(codigos_validos)].astype(float)
    n = len(x)
    if n == 0:
        return []

    def fila(indicador, resultado, frecuencia=None, porcentaje=None):
        return {
            "Dimensión": config.get("dimension", "Sin dimensión"),
            "Pregunta": pregunta,
            "Indicador": indicador,
            "Resultado": resultado,
            "Frecuencia": frecuencia,
            "Porcentaje": porcentaje,
            "n válido pregunta": n,
        }

    if pregunta == "P2":
        media = x.mean()
        desv = x.std(ddof=1)
        mediana = x.median()
        p25, p75 = x.quantile([.25, .75])
        return [
            fila("Edad media (DE)",
                 f"{formato_decimal(media)} años (DE: {formato_decimal(desv)})"),
            fila("Mediana (P25–P75)",
                 f"{formato_decimal(mediana)} años "
                 f"({formato_decimal(p25)}–{formato_decimal(p75)})"),
        ]

    n_cero = int(x.eq(0).sum())
    n_consume = int(x.between(1, 30).sum())
    # Ambas cantidades deben sumar n porque los códigos admitidos son 0..30.
    if n_cero + n_consume != n:
        raise ValueError("P15: existen códigos válidos fuera de 0 a 30; revisar configuración.")
    return [
        fila("No fumó cigarrillos (0 días)",
             f"{formato_decimal(100 * n_cero / n)} % (n={formato_numero(n_cero)})",
             n_cero, 100 * n_cero / n),
        fila("Fumó cigarrillos (1–30 días)",
             f"{formato_decimal(100 * n_consume / n)} % (n={formato_numero(n_consume)})",
             n_consume, 100 * n_consume / n),
    ]


def exportar_indicadores_por_dimension(indicadores_categoricos, indicadores_cuantitativos):
    """Unifica los indicadores de todas las preguntas para las tablas por dimensión.

    Las variables cuantitativas no se resumen por su categoría modal:
    P2 conserva media/DE y mediana/cuartiles; P15 conserva 0 frente a 1-30 días.
    """
    filas = []

    for fila in indicadores_categoricos:
        porcentaje = fila["% pregunta"]
        frecuencia = fila["n categoría"]
        filas.append({
            "Dimensión": fila["Dimensión"],
            "Pregunta": fila["Pregunta"],
            "Indicador": fila["Indicador"],
            "Resultado": (
                f"{formato_decimal(porcentaje)} % "
                f"(n={formato_numero(frecuencia)})"
            ),
            "Criterio": fila["Criterio"],
            "Frecuencia": frecuencia,
            "Porcentaje": porcentaje,
            "n válido pregunta": fila["n válido pregunta"],
        })

    for fila in indicadores_cuantitativos:
        filas.append({
            "Dimensión": fila["Dimensión"],
            "Pregunta": fila["Pregunta"],
            "Indicador": fila["Indicador"],
            "Resultado": fila["Resultado"],
            "Criterio": "Resumen cuantitativo",
            "Frecuencia": fila["Frecuencia"],
            "Porcentaje": fila["Porcentaje"],
            "n válido pregunta": fila["n válido pregunta"],
        })

    if not filas:
        return

    tabla_indicadores = pd.DataFrame(filas)
    # Mantiene el orden original de las preguntas dentro de cada dimensión.
    orden_preguntas = {pregunta: i for i, pregunta in enumerate(PREGUNTAS_EDA)}
    tabla_indicadores["_orden"] = tabla_indicadores["Pregunta"].map(orden_preguntas)
    tabla_indicadores = tabla_indicadores.sort_values(
        ["Dimensión", "_orden"], kind="stable"
    ).drop(columns="_orden")

    guardar_csv(
        tabla_indicadores,
        SALIDA / "resumen_indicadores_por_dimension.csv"
    )

    for dimension, bloque in tabla_indicadores.groupby("Dimensión", sort=True):
        mostrar = bloque[
            ["Pregunta", "Indicador", "Resultado", "n válido pregunta"]
        ].copy()
        mostrar["n válido pregunta"] = mostrar["n válido pregunta"].map(
            formato_numero
        )
        guardar_tabla_png(
            mostrar,
            SALIDA / f"resumen_{nombre_archivo(dimension)}.png",
            f"Dimensión: {dimension}",
            "Datos muestrales sin ponderar; denominador válido por pregunta.",
            ancho=13,
        )


def mostrar_tests_terminal(tabla):
    """Una sola tabla compacta para todas las pruebas."""
    columnas = ["Pregunta", "Prueba", "n", "Estadístico", "gl", "p", "V de Cramér", "r biserial", "r punto-biserial", "Estado"]
    vista = tabla[columnas].copy()
    vista["Prueba"] = vista["Prueba"].replace({
        "Chi-cuadrado de Pearson": "Chi2",
        "U de Mann-Whitney": "M-W",
    })
    vista["n"] = vista["n"].map(formato_numero)
    vista["Estadístico"] = vista["Estadístico"].map(lambda x: formato_decimal(x, 2))
    vista["gl"] = vista["gl"].map(formato_numero)
    vista["p"] = vista["p"].map(texto_p)
    for c in ["V de Cramér", "r biserial", "r punto-biserial"]:
        vista[c] = vista[c].map(lambda x: formato_decimal(x, 3))
    vista = vista.rename(columns={
        "Pregunta": "Preg.", "Estadístico": "Estad.",
        "V de Cramér": "V", "r biserial": "r_bis", "r punto-biserial": "r_pb",
    })
    print("\n" + "=" * 110)
    print("RESUMEN ÚNICO DE PRUEBAS EXPLORATORIAS (SIN PONDERAR)")
    print("=" * 110)
    print(vista.to_string(index=False))
    print("\nNota: los p convencionales no incorporan el diseño muestral complejo.")
    print("Revisar frecuencias esperadas cuando Estado = 'Revisar esperadas'.")


def main():
    if not RUTA_BASE.exists():
        raise FileNotFoundError(f"No se encontró la base Excel: {RUTA_BASE}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(RUTA_BASE)
    y = construir_y_p43(df)
    respuesta = exportar_respuesta(df, y)

    disponibles = [p for p in PREGUNTAS_EDA if p != "P43"]
    seleccion = disponibles if PREGUNTAS_ANALIZAR is None else PREGUNTAS_ANALIZAR
    desconocidas = set(seleccion) - set(disponibles)
    if desconocidas:
        raise ValueError(f"Preguntas no disponibles en PREGUNTAS_EDA: {sorted(desconocidas)}")

    pruebas, indicadores, incidencias = [], [], []
    indicadores_cuantitativos = []
    for pregunta in seleccion:
        config = PREGUNTAS_EDA[pregunta]
        tipo = config.get("tipo")
        try:
            if tipo in {"nominal", "ordinal"}:
                test, indicador = procesar_categorica(
                    df, y, pregunta, config,
                    hacer_grafico=pregunta in PREGUNTAS_GRAFICOS,
                    hacer_tabla=pregunta in PREGUNTAS_TABLAS_PNG,
                )
                pruebas.append(test)
                if indicador is not None:
                    indicadores.append(indicador)
            elif tipo == "cuantitativa":
                pruebas.append(procesar_cuantitativa(df, y, pregunta, config))
                # Las variables cuantitativas no se reducen a su categoría modal.
                filas = resumir_cuantitativa_general(df, pregunta, config)
                indicadores_cuantitativos.extend(filas)
                if filas:
                    mostrar = pd.DataFrame(filas)[["Indicador", "Resultado", "n válido pregunta"]].copy()
                    mostrar["n válido pregunta"] = mostrar["n válido pregunta"].map(formato_numero)
                    guardar_tabla_png(
                        mostrar,
                        SALIDA / f"{pregunta}_indicadores.png",
                        f"{pregunta}. Síntesis descriptiva",
                        "Respuestas válidas de la pregunta; datos muestrales sin ponderar.",
                    )
            else:
                incidencias.append({"Pregunta": pregunta, "Problema": f"Tipo no reconocido: {tipo}"})
        except Exception as error:
            incidencias.append({"Pregunta": pregunta, "Problema": f"{type(error).__name__}: {error}"})

    if pruebas:
        tabla_pruebas = pd.DataFrame(pruebas)
        guardar_csv(tabla_pruebas, SALIDA / "resumen_todos_los_tests.csv")
        mostrar_tests_terminal(tabla_pruebas)
    else:
        print("No se produjeron resultados de pruebas.")

    # Unificar preguntas categóricas y cuantitativas en las mismas tablas
    # por dimensión, conservando los resúmenes apropiados a cada escala.
    exportar_indicadores_por_dimension(indicadores, indicadores_cuantitativos)

    if indicadores_cuantitativos:
        tabla_cuantitativas = pd.DataFrame(indicadores_cuantitativos)
        guardar_csv(tabla_cuantitativas, SALIDA / "resumen_cuantitativas.csv")
        print("\nSÍNTESIS DE VARIABLES CUANTITATIVAS (SIN PONDERAR)")
        vista_cuantitativas = tabla_cuantitativas[[
            "Pregunta", "Indicador", "Resultado", "n válido pregunta"
        ]].copy()
        vista_cuantitativas["n válido pregunta"] = vista_cuantitativas["n válido pregunta"].map(formato_numero)
        print(vista_cuantitativas.to_string(index=False))

    if incidencias:
        registro = pd.DataFrame(incidencias)
        guardar_csv(registro, SALIDA / "incidencias.csv")
        print("\nATENCIÓN: algunas preguntas no se procesaron; revisar incidencias.csv")
        print(registro.to_string(index=False))

    print("\nVARIABLE RESPUESTA P43")
    print(respuesta.to_string(index=False))
    print(f"\nSalidas guardadas en: {SALIDA}")
    print("Resumen de pruebas listo para Excel: resumen_todos_los_tests.csv")


if __name__ == "__main__":
    main()
