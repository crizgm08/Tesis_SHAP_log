from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

from funciones_ana import ( PREGUNTAS_EDA,construir_y_p43, analizar_pregunta_y, analizar_asociacion_categorica  ) 

st.set_page_config(page_title= "EDA - ENPE 2023", page_icon="📊",layout="wide") ## recordar que esto es lo que se vera en la pestaña del buscador, no se vera en la pagina en dashboard general

st.title("Análisis exploratorio de preguntas — ENPE 2023") # titulo 

st.caption(
    "Variable respuesta: consumo de "
    "marihuana durante los últimos 30 días (P43)."
) # subtitulo

RUTA_BASE = Path(__file__).resolve().parent / "bdresp_exp.xlsx" #Path(__file__).resolve().parent / sirve para calcular de forma automática y exacta la ruta de la carpeta donde está guardada la base, script, etc


@st.cache_data #guardar en memoria los resultados de una función y evitar que se vuelva a ejecutar innecesariamente

def cargar_base(ruta, fecha_modificacion):
    return pd.read_excel(ruta)


if not RUTA_BASE.exists():
    st.error("No se encontró la base de datos.")
    st.stop()

df = cargar_base(str(RUTA_BASE),RUTA_BASE.stat().st_mtime)

y = construir_y_p43(df)

# -------------------------------------
# SELECCIONAR PREGUNTA/AQUI SE CONFIGURA EL BOTON PARA ELEGIR LA PREGUNTA QUE QUIERO QUE ANALICE
# -------------------------------------

pregunta = st.selectbox(
    "Selecciona una pregunta",
    list(PREGUNTAS_EDA.keys())
)

config = PREGUNTAS_EDA[pregunta]

st.subheader(f"{pregunta}: {config['enunciado']}")

# Información conceptual de la pregunta
with st.container(border=True):

    st.markdown(
        f"**Dimensión:** {config['dimension']}"
    )

    if config.get("factor"):
     st.markdown(f"**Factor:** {config['factor']}")

# -------------------------------------
# EJECUTAR ANÁLISIS
# -------------------------------------

resultado = analizar_pregunta_y(df=df,pregunta=pregunta,y=y)

frecuencias = resultado["frecuencias"]
tabla_y = resultado["tabla_y"]


# -------------------------------------
# TABLA DE FRECUENCIAS
# -------------------------------------

st.header("1. Tabla de frecuencias")

st.dataframe(
    frecuencias.round(2),
    hide_index=True
)


# -------------------------------------
# GRÁFICO DE DISTRIBUCIÓN
# -------------------------------------

st.header("2. Distribución de respuestas")

st.bar_chart(
    frecuencias.set_index("Respuesta")["Porcentaje"]
)


# -------------------------------------
# TABLA DE CONSUMO SEGÚN Y
# -------------------------------------

st.header("3. Consumo de marihuana según respuesta")

st.dataframe(
    tabla_y.round(2),
    hide_index=True
)


# -------------------------------------
# GRÁFICO COMPARATIVO
# -------------------------------------

st.header("4. Porcentaje de consumo por categoría")

grafico = alt.Chart(tabla_y).mark_bar().encode(
    x=alt.X(
        "Respuesta:N",
        sort=tabla_y["Respuesta"].tolist(),
        title="Categorías de respuesta"
    ),
    y=alt.Y(
        "% consumo:Q",
        title="Porcentaje de consumo (%)"
    ),
    tooltip=[
        "Código:Q",
        "Respuesta:N",
        "Total:Q",
        "Y=1:Q",
        alt.Tooltip("% consumo:Q", format=".2f")
    ]
)

st.altair_chart(
    grafico,
    use_container_width=True
)


# -------------------------------------
# CONCLUSIONES
# -------------------------------------

st.header("5. Conclusión descriptiva")

st.info(resultado["conclusion"])



#* -------------------------------------*
#* 6. ANÁLISIS DE ASOCIACIÓN ESTADÍSTICA*
#* -------------------------------------*

st.header("6. Análisis de asociación estadística")

# Obtener el tipo de variable configurado
tipo_variable = config["tipo"]

# Variables cuantitativas
if tipo_variable == "cuantitativa":

    st.info(
        "Esta variable es cuantitativa. "
        "No se aplica automáticamente chi-cuadrado "
        "ni V de Cramér. "
        "Se evaluará posteriormente un contraste "
        "adecuado a su naturaleza numérica."
    )

# Variables categóricas nominales u ordinales
elif tipo_variable in ["nominal", "ordinal"]:

    # Ejecutar el análisis una sola vez
    asociacion = analizar_asociacion_categorica(
        tabla_y
    )

    if not asociacion["calculable"]:

        st.warning(asociacion["motivo"])

    else:

        alpha = 0.05

        #* Presentar el valor p*
        p = asociacion["p_valor"]

        texto_p = (
            "< 0,001"
            if p < 0.001
            else f"{p:.4f}"
        )

        #* Indicadores principales*
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Chi-cuadrado",
            f"{asociacion['chi2']:.3f}"
        )

        col2.metric(
            "Grados de libertad",
            asociacion["grados_libertad"]
        )

        col3.metric(
            "Valor p",
            texto_p
        )

        col4.metric(
            "V de Cramér",
            f"{asociacion['v_cramer']:.4f}"
        )

        #* Interpretación del contraste*
        st.markdown("### Contraste de hipótesis")

        st.write(
            "**H₀:** La pregunta seleccionada "
            "y el consumo reciente son independientes."
        )

        st.write(
            "**H₁:** Existe asociación entre ambas variables."
        )

        if p < alpha:

            st.success(
                "Se rechaza H₀ al nivel de significación "
                "del 5%, bajo los supuestos de la "
                "prueba convencional."
            )

        else:

            st.info(
                "No se rechaza H₀ al nivel de significación "
                "del 5%. Esto no demuestra independencia."
            )

        #* Diagnóstico de frecuencias esperadas*
        st.markdown("### Revisión de supuestos")

        st.write(
            f"Casos utilizados: {asociacion['n']:,}"
        )

        st.write(
            "Frecuencia esperada mínima: "
            f"{asociacion['min_esperada']:.2f}"
        )

        if asociacion["celdas_esperadas_bajas"] > 0:

            st.warning(
                "Existen "
                f"{asociacion['celdas_esperadas_bajas']} "
                "celdas con frecuencia esperada menor "
                "que 5. Se debe revisar la validez "
                "de la aproximación chi-cuadrado."
            )

        else:

            st.write(
                "Todas las frecuencias esperadas "
                "son al menos 5."
            )

        #* Mostrar frecuencias esperadas*
        with st.expander("Ver frecuencias esperadas"):

            st.dataframe(
                asociacion["tabla_esperadas"].round(2),
                hide_index=True
            )

        st.caption(
            "Prueba chi-cuadrado de Pearson y V de Cramér "
            "calculados con frecuencias muestrales "
            "sin ponderar. No se considera todavía "
            "el diseño muestral de la ENPE 2023."
        )

# Tipo de variable no reconocido
else:

    st.warning(
        f"El tipo de variable '{tipo_variable}' "
        "no está reconocido en la configuración."
    )


# -------------------------------------
# CONTROL DE CALIDAD
# -------------------------------------

with st.expander("Calidad de datos y observaciones utilizadas"):

    control = pd.DataFrame(
        resultado["control"].items(),
        columns=["Indicador", "Cantidad"]
    )

    st.dataframe(control, hide_index=True)

    st.caption(
        "Resultados descriptivos sin ponderar. "
        "Los códigos no clasificables se conservan "
        "en la base original."
    )
