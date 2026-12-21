
from pathlib import Path
import pandas as pd
import streamlit as st
from funciones_eda import PREGUNTAS,ENUNCIADOS, resumir_pregunta


st.set_page_config(
    page_title="EDA ENPE 2023",
    page_icon="📊",
    layout="wide"
)

st.title("Análisis descriptivo — ENPE 2023")

st.subheader(
    "Comparación de preguntas sobre consumo reciente de marihuana"
)

# st.info(
#     "Resultados muestrales sin ponderar. "
#     "La construcción definitiva de Y está pendiente."
# )


RUTA_BASE = Path(__file__).resolve().parent / "bdresp_exp.xlsx"

@st.cache_data
def cargar_base(ruta, fecha_modificacion):
    return pd.read_excel(ruta,usecols=["P38b", "P39", "P43"])


if not RUTA_BASE.exists():
    st.error(f"No se encontró la base: {RUTA_BASE}")
    st.stop()

df = cargar_base(str(RUTA_BASE),RUTA_BASE.stat().st_mtime)

# Calcular resultados
resultados = {
    pregunta: resumir_pregunta(df, pregunta)
    for pregunta in PREGUNTAS
}

st.header("Preguntas del cuestionario ENPE 2023")

with st.expander(
    "Consultar enunciados y alternativas",
    expanded=True
):

    for codigo, contenido in ENUNCIADOS.items():

        st.markdown(f"### {codigo}")

        st.markdown(
            f"**{contenido['pregunta']}**"
        )

        if contenido["detalle"]:
            st.caption(contenido["detalle"])

        st.write(
            f"**Alternativas:** {contenido['respuestas']}"
        )

        st.divider()

# Indicadores principales
st.header("1. Resumen general")

columnas = st.columns(3)

for columna, pregunta in zip(columnas, PREGUNTAS):

    r = resultados[pregunta]

    with columna:
        st.metric(
            label=pregunta,
            value=f"{r['pct_consumo']:.2f}%"
        )

        st.caption(
            f"{r['consumo']:,} consumidores / "
            f"{r['validos']:,} respuestas válidas"
        )

        st.metric(label="Respuestas fuera de la logica (NA,88,etc)",value=f"{r['pct_no_clasificables']:.2f}%")

# Tabla comparativa
resumen = pd.DataFrame([
    {
        "Pregunta": pregunta,
        "Respuestas válidas": r["validos"],
        "Consumo": r["consumo"],
        "No consumo": r["no_consumo"],
        "NaN": r["nan"],
        "Alter 88": r["codigo_88"],
        "Otros inválidos": r["otros_invalidos"],
        "% consumo": round(r["pct_consumo"], 2)
    }
    for pregunta, r in resultados.items()
])

st.subheader("Comparación descriptiva")

st.dataframe(resumen,hide_index=True)

st.bar_chart(resumen.set_index("Pregunta")["% consumo"])


# Distribución de cada pregunta

st.header("2. Distribución de respuestas")

pestanas = st.tabs(list(PREGUNTAS.keys()))

for pestana, pregunta in zip(pestanas, PREGUNTAS):

    r = resultados[pregunta]

    with pestana:

        st.subheader(r["descripcion"])

        tabla = r["tabla_frecuencias"]

        st.dataframe(tabla.round(2),hide_index=True)

        st.bar_chart(tabla.set_index("Respuesta")["Frecuencia"])

        st.caption(
            f"NaN: {r['nan']:,} | "
            f"Alter 88: {r['codigo_88']:,} | "
            f"Otros no válidos: {r['otros_invalidos']:,}"
        )



st.header("3. Consideraciones metodológicas")


