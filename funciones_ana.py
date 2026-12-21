import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats import mannwhitneyu, pointbiserialr

PREGUNTAS_EDA={

    "P1": {
        "enunciado": "Sexo",
        "dimension": "Sociodemográfica",
        "tipo": "nominal",
        "categoria": {
            1: "Hombre",
            2: "Mujer"
        }
    },

    "P2": {
        "enunciado": "Edad en años cumplidos",
        "dimension": "Sociodemográfica",
        "tipo": "cuantitativa",
        "categoria": {
            i: f"{i} años" for i in range(10, 26)
        }
    },

    "P3": {
        "enunciado": "¿Después de que sales del colegio o durante los fines de semana, ¿cuántas veces ocurre que tu padre, madre o apoderado/a no saben dónde estás? Ya sea por un período de una hora o más.",
        "dimension": "Familiar",
        "factor": "Conocimiento parental sobre la ubicación del estudiante",
        "tipo": "ordinal",
        "categoria": {
            1: "Nunca o casi nunca saben dónde estoy",
            2: "A veces no saben",
            3: "Siempre o casi siempre saben dónde estoy"
        }
    },

    "P5": {
        "enunciado": "¿Cuán atentos están tu padre, madre, apoderado/a (o alguno de ellos) respecto de lo que haces en el colegio?",
        "dimension": "Familiar",
        "factor": "Involucramiento parental en las actividades escolares",
        "tipo": "ordinal",
        "categoria": {
            1: "Mucho",
            2: "Bastante",
            3: "Poco",
            4: "Nada"
        }
    },

    "P7": {
        "enunciado": "Durante los fines de semana, ¿tu padre, madre, apoderado/a (o alguno de ellos) controlan a qué hora llegas a tu casa en la noche?",
        "dimension": "Familiar",
        "factor": "Supervisión parental de los horarios de llegada",
        "tipo": "nominal",
        "categoria": {
            1: "SÍ",
            2: "NO"
        }
    },

    "P8": {
        "enunciado": "Cuando sales de la casa en las tardes o en los fines de semana, ¿tu padre, madre, apoderado/a (o alguno de ellos) te preguntan y/o esperan que tú les digas a dónde vas?",
        "dimension": "Familiar",
        "factor": "Supervisión parental de las salidas del estudiante",
        "tipo": "nominal",
        "categoria": {
            1: "SÍ",
            2: "NO"
        }
    },

    "P9": {
            "enunciado": "En general, ¿cuánto crees que tu padre, madre, apoderado/a (o alguno de ellos) conocen a tus amigos y amigas más cercanos/as?",
            "dimension": "Familiar",
            "factor": "Conocimiento parental de las amistades cercanas",
            "tipo": "ordinal",
            "categoria": {
                1: "Bastante",
                2: "Más o menos",
                3: "Poco"
            }
        },

    "P15": {
        "enunciado": "¿Cuántos días has fumado cigarrillos en los últimos 30 días?",
        "dimension": "Conductual",
        "factor": "Consumo reciente de tabaco",
        "interpretacion": (
            "Mide el número de días en que el estudiante "
            "ha fumado cigarrillos durante los últimos 30 días."
        ),
        "tipo": "cuantitativa",
        "categoria": {
            i: f"{i} días" for i in range(31)
        }
    },

    "P34a": {
        "enunciado": "¿Cuál crees tú que es el riesgo que corre una persona que hace alguna de estas cosas? - Probar marihuana una o dos veces",
        "dimension": "Individual y perceptual",
        "factor": "Percepción de riesgo del consumo experimental de marihuana",
        "tipo": "ordinal",
        "categoria": {
            1: "Ningún riesgo",
            2: "Riesgo leve",
            3: "Riesgo moderado",
            4: "Riesgo grande",
            9: "No sé",
        }
    },

    "P34b": {
            "enunciado": "¿Cuál crees tú que es el riesgo que corre una persona que hace alguna de estas cosas? - Fumar marihuana una o dos veces por semana (frecuentemente)",
            "dimension": "Individual y perceptual",
            "factor": "Percepción de riesgo del consumo frecuente de marihuana",
            "tipo": "ordinal",
            "categoria": {
                1: "Ningún riesgo",
                2: "Riesgo leve",
                3: "Riesgo moderado",
                4: "Riesgo grande",
                9: "No sé",
            }
        },

    "P41": {
            "enunciado": "¿Cuán difícil te sería conseguir marihuana, si quisieras hacerlo?",
            "dimension": "Individual y perceptual",
            "factor": "Accesibilidad percibida a la marihuana",
            "tipo": "ordinal",
            "categoria": {
                1: "Me sería muy fácil",
                2: "Me sería fácil",
                3: "Me sería difícil",
                4: "Me sería muy difícil",
                5: "No podría conseguirla",
                9: "No sé"
                }
            },

    "P43": {
            "enunciado": "¿Cuántos días has consumido marihuana en los últimos 30 días?",
            "factor": "Consumo de marihuana",
            "dimension": "Variable respuesta",
            "tipo": "cuantitativa",
           },

    "P73a": {
            "enunciado": "Las personas que fuman marihuana pueden dejar de hacerlo cuando quieran",
            "dimension": "Individual y perceptual",
            "factor": "Creencias sobre la facilidad de abandonar el consumo de marihuana",
            "tipo": "ordinal",
            "categoria": {
                1: "Muy en desacuerdo",
                2: "En desacuerdo",
                3: "De acuerdo",
                4: "Muy de acuerdo"
            }
        },

    "P73b": {
                "enunciado": "Probar marihuana una o dos veces no hace daño",
                "dimension": "Individual y perceptual",
                "factor": "Creencias sobre la inocuidad del consumo experimental de marihuana",
                "tipo": "ordinal",
                "categoria": {
                    1: "Muy en desacuerdo",
                    2: "En desacuerdo",
                    3: "De acuerdo",
                    4: "Muy de acuerdo"
                }
            },

    "P73c": {
        "enunciado": "La mayoría de los y las jóvenes fuman marihuana",
        "dimension": "Individual y perceptual",
        "factor": "Percepción de prevalencia del consumo de marihuana entre jóvenes",
        "tipo": "ordinal",
        "categoria": {
            1: "Muy en desacuerdo",
            2: "En desacuerdo",
            3: "De acuerdo",
            4: "Muy de acuerdo"
                    }
            },

    "P74a": {
        "enunciado": "¿Cuándo fue la última vez que te ofrecieron alguna de estas drogas, sea para comprar o probar? - Marihuana",
        "dimension": "Social y comunitaria",
        "factor": "Exposición a ofertas de marihuana",
        "tipo": "ordinal",
        "categoria": {
            1: "Durante los últimos 30 días",
            2: "Hace más de un mes, pero menos de un año",
            3: "Hace más de un año",
            4: "Nunca me han ofrecido",
        }
    },

    "P75": {
        "enunciado": "Pensando en la última vez que te ofrecieron marihuana, ¿en qué lugar te la ofrecieron?",
        "dimension": "Social y comunitaria",
        "factor": "Contexto espacial de exposición a ofertas de marihuana",
        "tipo": "nominal",
        "categoria": {
            1: "En tu casa",
            2: "En tu colegio",
            3: "En los alrededores de tu colegio",
            4: "En una fiesta, junta, discoteca, recitales",
            5: "En la casa de un amigo o amiga",
            6: "En los alrededores de tu casa",
            7: "Por internet, mail o chateando",
            8: "Nunca me han ofrecido"
                }
    },
    
    "P76": {
        "enunciado": "Y esa última vez que te ofrecieron marihuana, ¿quién te la ofreció?",
        "dimension": "Social y comunitaria",
        "factor": "Vínculo social con la persona que ofrece marihuana",
        "tipo": "nominal",
        "categoria": {
            1: "Algún familiar",
            2: "Algún amigo o amiga",
            3: "Alguien que conoces pero no es tu amigo o amiga",
            4: "Alguien que tú no conoces",
            5: "Mi pareja, pololo/polola",
            6: "Nunca me han ofrecido"
            }
        },

    "P79": {
                "enunciado": "¿Has conversado con tu padre, madre o apoderado/a acerca de las consecuencias del consumo de drogas?",
                "dimension": "Familiar",
                "factor": "Comunicación familiar sobre las consecuencias del consumo de drogas",
                "tipo": "nominal",
                "categoria": {
                    1: "SÍ",
                    2: "NO"
                }
            },

    "P81": {
            "enunciado": "Pensando en tu padre, madre o apoderado/a, ¿crees que hayan consumido alguna droga cuando eran jóvenes? (no consideres alcohol, cigarrillos o tranquilizantes)",
            "dimension": "Familiar",
            "factor": "Percepción de antecedentes de consumo de drogas en figuras parentales",
            "tipo": "nominal",
            "categoria": {
                1: "SÍ",
                2: "NO"
            }
        },
    
    "P82c":{
        "enunciado": " Si tu papá descubriera que fumas marihuana",
        "dimension": "Familiar",
        "factor": "Desaprobación paterna percibida frente al consumo de marihuana",
        "tipo": "ordinal",
        "categoria": {
            1: "Extremadamente molesto(a)",
            2: "Bastante molesto(a)",
            3: "Algo molesto(a)",
            4: "Poco molesto",
            5: "Indiferente",
            6: "No aplica"
        }
    },

    "P82d":{
            "enunciado": " Si tu mamá descubriera que fumas marihuana",
            "dimension": "Familiar",
            "factor": "Desaprobación materna percibida frente al consumo de marihuana",
            "tipo": "ordinal",
            "categoria": {
                1: "Extremadamente molesto(a)",
                2: "Bastante molesto(a)",
                3: "Algo molesto(a)",
                4: "Poco molesto",
                5: "Indiferente",
                6: "No aplica"
            }
        },

    "P85":{
            "enunciado": " En general, ¿consideras que en tu colegio hay drogas, es decir, algunos estudiantes traen, prueban o se pasan droga entre ellos dentro del colegio?",
            "dimension": "Escolar",
            "factor": "Percepción de presencia de drogas dentro del establecimiento escolar",
            "tipo": "nominal",
            "categoria": {
                1: "SÍ",
                2: "NO"
            } 
        },

    "P86":{
            "enunciado": " ¿Y consideras que en los alrededores de tu colegio hay drogas, es decir, algunos estudiantes traen, prueban o se pasan droga entre ellos en las afueras o cercanías del colegio?",
            "dimension": "Escolar",
            "factor": "Percepción de presencia de drogas en el entorno del establecimiento escolar",
            "tipo": "nominal",
            "categoria": {
                1: "SÍ",
                2: "NO"
            }
        },

    "P87": {
            "enunciado": "¿Cuán probable es que termines cuarto medio?",
            "dimension": "Escolar",
            "factor": "Expectativas de finalización escolar",
            "tipo": "ordinal",
            "categoria": {
                1: "Es seguro",
                2: "Muy probable",
                3: "Más o menos probable",
                4: "Poco probable",
                5: "Imposible"
            }
        },

    "P88a": {
            "enunciado": "Durante los últimos 12 meses, ¿cuán seguido te ha tocado estar cerca de alguien o alrededor de un grupo que ha estado consumiendo alguna de estas sustancias con el evidente propósito de volarse, drogarse o embriagarse? - Marihuana",
            "dimension": "Social y comunitaria",
            "factor": "Exposición social al consumo de marihuana",
            "tipo": "ordinal",
            "categoria": {
                1: "Nunca",
                2: "Casi nunca",
                3: "De vez en cuando",
                4: "Bastante seguido",
                5: "Muy seguido",
            }
        },

    
    "CURSO": {
        "enunciado": "Curso o nivel escolar del estudiante",
        "dimension": "Sociodemográfica",
        "tipo": "ordinal",
        "categoria": {
            1: "8° básico",
            2: "1° medio",
            3: "2° medio",
            4: "3° medio",
            5: "4° medio"
        }
    }

    
}

def construir_y_p43(df: pd.DataFrame) -> pd.Series:
    """
    Construye la respuesta binaria utilizando P43.

    0: No consumió durante los últimos 30 días.
    1: Consumió durante los últimos 30 días.
    NA: Respuesta no clasificable.
    """

    if "P43" not in df.columns:
        raise KeyError("No existe P43 en la base.")

    p43 = pd.to_numeric(df["P43"], errors="coerce")

    y = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64",
        name="Y"
    )

    y.loc[p43.eq(0)] = 0
    y.loc[p43.isin(range(1, 31))] = 1

    return y

def analizar_pregunta_y(df,pregunta:str,y) :

    if pregunta not in PREGUNTAS_EDA:   # ojo que con esto lo que yo hago es revisar si pregunta no se encuentra dentro de PREGUNTAS_EDA
        raise ValueError(f"No es valido el tipo de elemento:{pregunta}")  # el raise valuerror, provoca que si cae en el if entonces lance un error provocado y que puedo indicar dentro del ValueError(), aqui el valor es aceptable, pero imposible que sea por ejemplo una con numero entero 76, y en la misma funcion se define que debe ser str

    if pregunta not in PREGUNTAS_EDA:
        raise KeyError(f"No existe este elemento en la lista: {pregunta}")  ## este keyerror, es mas para cuando tengo una lista y un valor particular de la lista no se encuentra

    if not df.index.equals(y.index):
        raise ValueError("Los índices de df e Y no coinciden.")

    configuracion = PREGUNTAS_EDA[pregunta]  ## aqui pregunta sera un item particular por ejemplo "P87", y configuracion tendra todos sus detalles
    categorias = configuracion["categoria"] ## como configuracion es la pregunta "P87", por ejemplo, entonces entre [], le doy esa parte particular de "categoria", es decir tendra: {1: 'Es seguro', 2: 'Muy probable', 3: 'Más o menos probable', 4: 'Poco probable', 5: 'Imposible'}
    codigos = list(categorias.keys()) # con "categorias.keys()", obtengo las claves del diccionario 1,2,3,4, etc, sin sus especificaciones, solo numero

    # Convertir a numérico sin modificar la base
    original = df[pregunta] #aqui voy a la base de datos y le doy todos los resultados que aparecen para el campo de la pregunta que le doy, por ejemplo "P87"
    x = pd.to_numeric(original, errors="coerce") #errors='coerce' sirve para forzar la conversión de datos y transformar automáticamente cualquier valor inválido o problemático en NaN 

    # Identificar respuestas válidas
    validos_x = x.isin(codigos) #filtrar datos buscando si los elementos de una columna se encuentran dentro de una lista de opciones que tú le definas, es decir, pregunta: "¿Este valor está en mi lista de permitidos?, y devuelve los que le indico que filtre,dando todo lo que tiene en sus otras filas ya que es un filtro general por esos valores
    validos_y = y.isin([0, 1])

     #TABLA DE FRECUENCIAS
    conteos = x[validos_x].value_counts() #sirve para contar cuántas veces se repite cada valor único en una columna de un DataFrame (o en una Serie)

    frecuencias = pd.DataFrame({"Código": codigos,"Respuesta": [categorias[c] for c in codigos]}) # creo un dataframe con dos campos, donde pongo lo que tiene codigo y la otra en categoria que defini más arriba

    frecuencias["Frecuencia"] = (frecuencias["Código"].map(conteos).fillna(0).astype(int))

    n_validos_x = int(validos_x.sum())

    frecuencias["Porcentaje"] = (
        frecuencias["Frecuencia"] / n_validos_x * 100
        if n_validos_x > 0 else float("nan"))

    # TABLA DE CONSUMO SEGÚN Y
   
    comparables = validos_x & validos_y #Para cada estudiante, comprueba si tiene una respuesta válida en P87 Y TAMBIÉN una clasificación válida de consumo según P43. Marca True solamente cuando se cumplen ambas condiciones. el &, es la condicion que ve que se cumpla lo de X y Y, si es asi le da un true

    cruce = pd.crosstab(x[comparables],y[comparables]) #aqui creo la tabla de contingencia

    cruce = cruce.reindex(index=codigos,columns=[0, 1],fill_value=0)

    tabla_y = pd.DataFrame({"Código": codigos,"Respuesta": [categorias[c] for c in codigos],"Y=0": cruce[0].to_numpy(),"Y=1": cruce[1].to_numpy()})

    tabla_y["Total"] = tabla_y["Y=0"] + tabla_y["Y=1"]

    tabla_y["% consumo"] = (
        tabla_y["Y=1"]
        / tabla_y["Total"].replace(0, float("nan"))* 100)

    # CONTROL DE CALIDAD
 
    control = {
        "Total": len(df),
        "X válidas": n_validos_x,
        "NaN en X": int(original.isna().sum()),
        "Código 88 en X": int(x.eq(88).sum()),
        "Otros no válidos en X": int(
            (~validos_x & original.notna() & ~x.eq(88)).sum()
        ),
        "X válida con Y no clasificable": int(
            (validos_x & ~validos_y).sum()
        ),
        "Casos comparables": int(comparables.sum())
    }

    # CONCLUSIÓN DESCRIPTIVA
 
    observadas = tabla_y[tabla_y["Total"] > 0]

    if observadas.empty:
        conclusion = "No hay observaciones comparables."
    else:
        mayor = observadas.loc[
            observadas["% consumo"].idxmax()
        ]
        menor = observadas.loc[
            observadas["% consumo"].idxmin()
        ]

        conclusion = (
            f"El mayor porcentaje de consumo se observa en "
            f"'{mayor['Respuesta']}' "
            f"({mayor['% consumo']:.2f}%, n={mayor['Total']}). "
            f"El menor corresponde a '{menor['Respuesta']}' "
            f"({menor['% consumo']:.2f}%, n={menor['Total']}). "
            "Estas diferencias son descriptivas y no "
            "establecen causalidad ni significación estadística."
        )

    return {
        "frecuencias": frecuencias,
        "tabla_y": tabla_y,
        "control": control,
        "conclusion": conclusion
    }



def analizar_asociacion_categorica(
    tabla_y: pd.DataFrame
) -> dict:
    """
    Calcula chi-cuadrado de Pearson y V de Cramér.

    Utiliza la tabla de contingencia ya generada
    por analizar_pregunta_y().

    No aplica ajustes por diseño muestral.
    """

    # 1. Conservar categorías con observaciones
    tabla = tabla_y.loc[
        tabla_y["Total"] > 0,
        ["Respuesta", "Y=0", "Y=1"]
    ].copy()

    # 2. Matriz de frecuencias observadas
    observadas = tabla[["Y=0", "Y=1"]].to_numpy()

    # 3. Comprobar que el contraste sea calculable
    if (
        len(tabla) < 2
        or (observadas.sum(axis=0) == 0).any()
    ):
        return {
            "calculable": False,
            "motivo": (
                "Se requieren al menos dos categorías "
                "observadas de X y presencia de ambos "
                "valores de Y."
            )
        }

    # 4. Prueba chi-cuadrado de Pearson
    prueba = chi2_contingency(
        observadas,
        correction=False
    )

    # 5. Tamaño muestral y dimensiones
    n = int(observadas.sum())

    filas, columnas = observadas.shape

    # 6. V de Cramér
    v_cramer = (
        prueba.statistic
        / (n * min(filas - 1, columnas - 1))
    ) ** 0.5

    # 7. Comprobar frecuencias esperadas
    esperadas = prueba.expected_freq

    celdas_bajas = int((esperadas < 5).sum())

    # 8. Tabla de frecuencias esperadas
    tabla_esperadas = pd.DataFrame({
        "Respuesta": tabla["Respuesta"].to_numpy(),
        "Esperada Y=0": esperadas[:, 0],
        "Esperada Y=1": esperadas[:, 1]
    })

    return {
        "calculable": True,
        "chi2": float(prueba.statistic),
        "p_valor": float(prueba.pvalue),
        "grados_libertad": int(prueba.dof),
        "v_cramer": float(v_cramer),
        "n": n,
        "min_esperada": float(esperadas.min()),
        "celdas_esperadas_bajas": celdas_bajas,
        "tabla_esperadas": tabla_esperadas
    }


def analizar_cuantitativa_y(
    df: pd.DataFrame,
    pregunta: str,
    y: pd.Series,
    configuracion: dict
) -> dict:
    """
    Compara una variable cuantitativa entre Y=0 e Y=1.

    Calcula:
    - Estadísticos descriptivos por grupo.
    - Prueba U de Mann-Whitney.
    - Correlación biserial de rangos.

    Análisis convencional sin ajuste por diseño muestral.
    """

    # 1. Recuperar los valores de la variable
    x = pd.to_numeric(
        df[pregunta],
        errors="coerce"
    )

    # 2. Obtener los códigos válidos
    codigos_validos = list(
        configuracion["categoria"].keys()
    )

    # 3. Seleccionar observaciones comparables
    comparables = (
        x.isin(codigos_validos)
        & y.isin([0, 1])
    )

    datos = pd.DataFrame({
        "X": x.loc[comparables].astype(float),
        "Y": y.loc[comparables].astype(int)
    })

    # 4. Separar los grupos
    x0 = datos.loc[datos["Y"] == 0, "X"]
    x1 = datos.loc[datos["Y"] == 1, "X"]

    # 5. Estadísticos descriptivos
    resumen = []

    for nombre, grupo in [
        ("Y=0 (No consume)", x0),
        ("Y=1 (Consume)", x1)
    ]:

        resumen.append({
            "Grupo": nombre,
            "n": len(grupo),
            "Media": grupo.mean(),
            "Mediana": grupo.median(),
            "Desv. estándar": grupo.std(),
            "P25": grupo.quantile(0.25),
            "P75": grupo.quantile(0.75),
            "% ceros": (
                100 * grupo.eq(0).mean()
                if len(grupo) > 0
                else float("nan")
            )
        })

    tabla_resumen = pd.DataFrame(resumen)

    # 6. Verificar si se puede realizar el contraste
    if (
        x0.empty
        or x1.empty
        or datos["X"].nunique() < 2
    ):

        return {
            "calculable": False,
            "tabla_resumen": tabla_resumen,
            "motivo": (
                "No hay suficientes grupos o variación "
                "para aplicar Mann-Whitney."
            )
        }

    # 7. Prueba U de Mann-Whitney
    prueba = mannwhitneyu(
        x1,
        x0,
        alternative="two-sided",
        method="asymptotic"
    )

    # 8. Correlación biserial de rangos
    n1 = len(x1)
    n0 = len(x0)

    r_biserial = (
        2 * prueba.statistic / (n1 * n0)
    ) - 1

    # 9. Correlación punto-biserial
    correlacion = pointbiserialr(
        datos["Y"],
        datos["X"]
    )

    # 10. Entregar los resultados
    return {
        "calculable": True,
        "tabla_resumen": tabla_resumen,
        "n": len(datos),
        "u": float(prueba.statistic),
        "p_valor": float(prueba.pvalue),
        "r_biserial": float(r_biserial),
        "r_punto_biserial": float(correlacion.statistic),
        "p_correlacion": float(correlacion.pvalue)
    }


# Y = construir_y_p43(pd.read_excel("bdresp_exp.xlsx"))
# resultados = analizar_pregunta_y(pd.read_excel("bdresp_exp.xlsx"),"P87",Y)

# print(resultados["frecuencias"])
# print(resultados["tabla_y"])
# print(resultados["control"])
# print(resultados["conclusion"])