import pandas as pd

df=pd.read_excel("bdresp_exp.xlsx")

def explorar_base(df) :

    if not isinstance(df, pd.DataFrame):
        raise TypeError("El argumento debe ser un Dataframe")

    n_filas, n_columnas = df.shape

    dimensiones= { "observaciones": n_filas, "variables": n_columnas}

    ### para conocer el tipo de datos
     
    tipos=df.dtypes.value_counts()

    faltantes=pd.DataFrame({
        "tipo":df.dtypes,
        "n_faltantes":df.isna().sum(),
        "pct_faltantes": df.isna().mean()*100
    })

    conteo_88 = df.eq(88).sum()

    # Ordenar de mayor a menor frecuencia
    conteo_88 = conteo_88.sort_values(ascending=False)

    # Preguntas que queremos investigar
    preguntas = ["P43", "P87"]

    for pregunta in preguntas:

        print(f"\n{'=' * 40}")
        print(f"DISTRIBUCIÓN DE {pregunta}")
        print(f"{'=' * 40}")

        # Frecuencia de cada valor, incluyendo NaN
        frecuencias = (
            df[pregunta]
            .value_counts(dropna=False)
            .sort_index()
        )

    a = df["P43"].value_counts(dropna=False).sort_index()

    return{"Dimensiones": dimensiones, "Tipos": tipos, "Faltantes":faltantes,"Conteo":conteo_88, "Frecuencias":frecuencias, "a":a } 


resultado= explorar_base(df)

print(resultado["Dimensiones"])
print(resultado["Tipos"])

print("\nVARIABLES CON MÁS VALORES FALTANTES")

print(resultado["Faltantes"].head(15).round(2))

print("\nVARIABLES CON VALORES 88")

print(resultado["Conteo"].head(30))

print("\nFRECUENCIAS")

print(resultado["Frecuencias"])

print("DISTRIBUCIÓN DE P43")

print(resultado["a"])








