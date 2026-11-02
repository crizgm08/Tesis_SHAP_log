
import pandas as pd

PREGUNTAS = {
    "P38b": {
        "descripcion": "Frecuencia de consumo en los últimos 30 días",
        "categorias": {
            0: "Nunca",
            1: "1-2 veces",
            2: "3-5 veces",
            3: "6-9 veces",
            4: "10-19 veces",
            5: "20-39 veces",
            6: "40 o más veces"
        },
        "consumo": list(range(1, 7))
    },

    "P39": {
        "descripcion": "Momento del último consumo de marihuana",
        "categorias": {
            1: "Últimos 30 días",
            2: "Más de un mes, menos de un año",
            3: "Más de un año",
            4: "Nunca ha probado"
        },
        "consumo": [1]
    },

    "P43": {
        "descripcion": "Días de consumo en los últimos 30 días",
        "categorias": {
            i: f"{i} días" for i in range(31)
        },
        "consumo": list(range(1, 31))
    }
}


def resumir_pregunta(df: pd.DataFrame, pregunta: str) -> dict:
    """
    Calculos descriptivos
    """

    if pregunta not in PREGUNTAS:
        raise ValueError(f"Pregunta no configurada: {pregunta}")

    if pregunta not in df.columns:
        raise KeyError(f"No existe la columna {pregunta}")

    config = PREGUNTAS[pregunta]

    original = df[pregunta]
    valores = pd.to_numeric(original, errors="coerce")

    # Categorías permitidas por el cuestionario
    codigos = list(config["categorias"].keys())

    # Identificar respuestas válidas
    validos = valores.isin(codigos)

    # Identificar respuestas no clasificables
    faltantes = original.isna()
    codigo_88 = valores.eq(88)

    otros_invalidos = ~(
        validos | faltantes | codigo_88
    )

    # Conteos generales
    n_total = len(df)
    n_validos = int(validos.sum())

    n_consumo = int(
        valores.isin(config["consumo"]).sum()
    )

    n_no_consumo = n_validos - n_consumo

    # Porcentaje de consumo entre respuestas válidas
    pct_consumo = (
        n_consumo / n_validos * 100
        if n_validos > 0 else float("nan")
    )

    # Tabla de frecuencias
    frecuencias = (
        valores[validos]
        .value_counts()
        .reindex(codigos, fill_value=0)
    )

    tabla = pd.DataFrame({
        "Respuesta": [
            config["categorias"][codigo]
            for codigo in codigos
        ],
        "Frecuencia": frecuencias.to_numpy()
    })

    tabla["Porcentaje"] = (
        tabla["Frecuencia"] / n_validos * 100
        if n_validos > 0 else float("nan")
    )

    return {
        "pregunta": pregunta,
        "descripcion": config["descripcion"],
        "total": n_total,
        "validos": n_validos,
        "consumo": n_consumo,
        "no_consumo": n_no_consumo,
        "pct_consumo": pct_consumo,
        "nan": int(faltantes.sum()),
        "codigo_88": int(codigo_88.sum()),
        "otros_invalidos": int(otros_invalidos.sum()),
        "tabla_frecuencias": tabla
    }

