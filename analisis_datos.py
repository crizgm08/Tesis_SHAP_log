import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

RUTA_BASE = Path(__file__).resolve().parent / "bdresp_exp.xlsx" #Path(__file__).resolve().parent / sirve para calcular de forma automática y exacta la ruta de la carpeta donde está guardada la base, script, etc

def cargar_base(ruta, fecha_modificacion):
    return pd.read_excel(ruta)


df = cargar_base(str(RUTA_BASE),RUTA_BASE.stat().st_mtime)


edad = pd.to_numeric(df["P2"], errors="coerce")

# filtro_edad = edad.between(10, 25)

# print("Total de observaciones:", len(df))
# print("Edades entre 10 y 25:", filtro_edad.sum())
# print("Código 88:", edad.eq(88).sum())

# print("\nValores excluidos del rango:")
# print(
#     edad.loc[~filtro_edad]
#     .value_counts(dropna=False)
#     .sort_index()
# )


# edad = pd.to_numeric(df["P2"], errors="coerce")
# curso = pd.to_numeric(df["CURSO"], errors="coerce")

# # quedarnos con edades válidas entre 10 y 25
# filtro = edad.between(10, 25) & curso.isin([1, 2, 3, 4, 5])

# tabla = pd.crosstab(
#     edad[filtro],
#     curso[filtro]
# )

# print(tabla)


# plt.figure(figsize=(8, 6))
# plt.imshow(tabla, aspect="auto")
# plt.colorbar(label="Frecuencia")

# plt.xticks(
#     ticks=range(len(tabla.columns)),
#     labels=tabla.columns
# )
# plt.yticks(
#     ticks=range(len(tabla.index)),
#     labels=tabla.index
# )

# plt.xlabel("CURSO")
# plt.ylabel("Edad (P2)")
# plt.title("Distribución de edad según curso")
# plt.show()

# def explorar_base(df) :

#     if not isinstance(df, pd.DataFrame):
#         raise TypeError("El argumento debe ser un Dataframe")

#     n_filas, n_columnas = df.shape

#     dimensiones= { "observaciones": n_filas, "variables": n_columnas}

#     ### para conocer el tipo de datos
     
#     tipos=df.dtypes.value_counts()

#     faltantes=pd.DataFrame({
#         "tipo":df.dtypes,
#         "n_faltantes":df.isna().sum(),
#         "pct_faltantes": df.isna().mean()*100
#     })

#     conteo_88 = df.eq(88).sum()

#     # Ordenar de mayor a menor frecuencia
#     conteo_88 = conteo_88.sort_values(ascending=False)

#     # Preguntas que queremos investigar
#     preguntas = ["P43", "P87"]

#     for pregunta in preguntas:

#         print(f"\n{'=' * 40}")
#         print(f"DISTRIBUCIÓN DE {pregunta}")
#         print(f"{'=' * 40}")

#         # Frecuencia de cada valor, incluyendo NaN
#         frecuencias = (
#             df[pregunta]
#             .value_counts(dropna=False)
#             .sort_index()
#         )

#     a = df["P43"].value_counts(dropna=False).sort_index()

#     return{"Dimensiones": dimensiones, "Tipos": tipos, "Faltantes":faltantes,"Conteo":conteo_88, "Frecuencias":frecuencias, "a":a } 


# resultado= explorar_base(df)

# print(resultado["Dimensiones"])
# print(resultado["Tipos"])

# print("\nVARIABLES CON MÁS VALORES FALTANTES")

# print(resultado["Faltantes"].head(15).round(2))

# print("\nVARIABLES CON VALORES 88")

# print(resultado["Conteo"].head(30))

# print("\nFRECUENCIAS")

# print(resultado["Frecuencias"])

# print("DISTRIBUCIÓN DE P43")

# print(resultado["a"])





# def validar_respuesta(df):

#     columnas=["P43","P38b"]

#     for columna in columnas:
#         if columna not in df.columns:
#             raise KeyError(f"No existe la columna {columna}")

#     p43= pd.to_numeric(df["P43"], errors="coerce") # convierte una columna de un dataframe a numeros, transformando automaticamente cualquier texto
#                                                    # o error en valores vacios (NA), el errors es una regla de seguridad,que si encuentra un dato que no se púeda transformar a numero no se rompa el programa. simplemente lo convierta en NA
    
#     p38b= pd.to_numeric(df["P38b"], errors="coerce")

#     # 3. Construye Y a partir de P43
#     y=pd.Series(pd.NA, index=df.index,dtype="Int64", name="Y") #para crear una columna nueva,dtype="Int64":define que la columna aceptara solo numeros enteros, el "I", dice que puede aceptar valores numeros enteros y vacios (NA)

#     y.loc[p43.eq(0)] = 0
#     y.loc[p43.isin(range(1, 31))] = 1

#     # 4. Construir indicador auxiliar desde P38b
#     y_aux = pd.Series(
#         pd.NA,
#         index=df.index,
#         dtype="Int64",
#         name="Y_aux"
#     )

#     y_aux.loc[p38b.eq(0)] = 0
#     y_aux.loc[p38b.isin(range(1, 7))] = 1

#     # 5. Tabla cruzada de concordancia
#     # -1 representa una respuesta sin clasificar
#     tabla = pd.crosstab(
#         y.fillna(-1).astype(int),
#         y_aux.fillna(-1).astype(int)
#     )

#     tabla = tabla.reindex(
#         index=[0, 1, -1],
#         columns=[0, 1, -1],
#         fill_value=0
#     )

#     # 6. Contabilizar concordancias y discordancias
#     concordantes = int(
#         tabla.loc[0, 0] + tabla.loc[1, 1]
#     )

#     discordantes = int(
#         tabla.loc[0, 1] + tabla.loc[1, 0]
#     )

#     # 7. Etiquetas para facilitar interpretación
#     tabla.index = ["P43: No", "P43: Sí", "P43: Sin clasificar"]
#     tabla.columns = ["P38b: No", "P38b: Sí", "P38b: Sin clasificar"]

#     return {
#         "Y": y,
#         "Y_aux": y_aux,
#         "tabla_concordancia": tabla,
#         "concordantes": concordantes,
#         "discordantes": discordantes
#     }


# resultados_y= validar_respuesta(df)

# print("\n Distribucion de Y")
# print(resultados_y["Y"].value_counts(dropna=False))

# print("\n Distribucion original de P38b")
# print(df["P38b"].value_counts(dropna=False))

# print("\n Tabla de concordancia")
# print(resultados_y["tabla_concordancia"])

# print("\n concordancias")
# print(resultados_y["concordantes"])

# print("\n discordancias")
# print(resultados_y["discordantes"])








# Recuperar los indicadores construidos anteriormente

# y43 = resultados_y["Y"]
# y38 = resultados_y["Y_aux"]

# # Pregunta 39: fecha del último consumo
# # Construir indicador desde P39
# p39 = pd.to_numeric(df["P39"], errors="coerce")

# y39 = pd.Series(
#     pd.NA,
#     index=df.index,
#     dtype="Int64"
# )

# y39.loc[p39.eq(1)] = 1
# y39.loc[p39.isin([2, 3, 4])] = 0

# # Reunir las tres mediciones
# comparacion = pd.DataFrame({
#     "P43": y43,
#     "P38b": y38,
#     "P39": y39
# })

# # Conservar casos clasificables en las tres preguntas
# comparables = comparacion.dropna().astype(int)

# # Tabla cruzada de las tres mediciones
# tabla = pd.crosstab(
#     index=[comparables["P43"], comparables["P38b"]],
#     columns=comparables["P39"]
# )

# print("\nCONCORDANCIA ENTRE LAS TRES PREGUNTAS")
# print(tabla)

# # Identificar casos donde las tres coinciden
# concordancia_total = (
#     comparables.nunique(axis=1) == 1
# )

# n_concordantes = concordancia_total.sum()
# n_comparables = len(comparables)

# print("\nOBSERVACIONES COMPARABLES:", n_comparables)
# print("CONCORDANCIA TOTAL:", n_concordantes)

# print(
#     "PORCENTAJE DE CONCORDANCIA:",
#     round(n_concordantes / n_comparables * 100, 2)
# )








# lo siguiente podria ir en la primera funcion del scripts de modelos_logisticos
"""
print("\nCONTROL DE CATEGORÍAS CON CERO EVENTOS")
    for variable in COVARIABLES_MODELO_1:
        tabla = pd.crosstab(base_modelo[variable], base_modelo["Y"])
        tabla = tabla.reindex(columns=[0, 1], fill_value=0)
        sin_eventos = tabla.index[tabla[1].eq(0)].tolist()
        sin_no_eventos = tabla.index[tabla[0].eq(0)].tolist()
        print(
            f"{variable}: categorías sin Y=1: {sin_eventos or 'ninguna'}; "
            f"sin Y=0: {sin_no_eventos or 'ninguna'}")
            """