from pathlib import Path
import pandas as pd
from funciones_ana import PREGUNTAS_EDA, construir_y_p43
from funciones_modelos import (preparar_base_modelo,construir_matriz_diseno,ajustar_modelo_logistico,generar_tabla_odds_ratios,preparar_base_modelo, construir_matriz_diseno_modelo_2)

RUTA_BASE = Path(__file__).resolve().parent / "bdresp_exp.xlsx"

COVARIABLES_MODELO_1 = ["P74a", "P88a", "P41", "P82d", "P34b", "P3", "P87", "CURSO", ]

REFERENCIAS_MODELO_1 = {"P74a": 4,"P88a": 1,"P41": 5,"P82d": 1,"P34b": 4,"P3": 3,"P87": 1,"CURSO": 1}

COVARIABLES_MODELO_2 = COVARIABLES_MODELO_1.copy()

REFERENCIAS_MODELO_2 = REFERENCIAS_MODELO_1.copy()

# Códigos ordenados de menor a mayor en cada escala.
ESCALAS_ORDINALES_MODELO_2 = {
    "P88a": [1, 2, 3, 4, 5],
    "P41": [1, 2, 3, 4, 5],
    "P82d": [1, 2, 3, 4, 5],
    "P34b": [1, 2, 3, 4],
    "P3": [1, 2, 3],
    "P87": [1, 2, 3, 4, 5],
    "CURSO": [1, 2, 3, 4, 5]
}

# Respuestas que NO pertenecen a la escala.
ESPECIALES_ORDINALES_MODELO_2 = {
    "P41": [9],
    "P82d": [6],
    "P34b": [9]
}

# ---------------------------------------
    # MODELO 3 — MODELO SIMPLIFICADO PARA SHAP
    # ---------------------------------------
COVARIABLES_MODELO_3 = [
        "P88a",
        "CURSO"
    ]

REFERENCIAS_MODELO_3 = {
        "P88a": 1,
        "CURSO": 1
    }

ESCALAS_ORDINALES_MODELO_3 = {
        "P88a": [1, 2, 3, 4, 5],
        "CURSO": [1, 2, 3, 4, 5]
    }

ESPECIALES_ORDINALES_MODELO_3 = {}

def main() -> None:
    if not RUTA_BASE.exists():
        raise FileNotFoundError(f"No se encontró la base: {RUTA_BASE}")

    df = pd.read_excel(RUTA_BASE)
    y = construir_y_p43(df)

    base_modelo, control = preparar_base_modelo(df=df, y=y,covariables=COVARIABLES_MODELO_1,preguntas_eda=PREGUNTAS_EDA,)

    print("\nMODELO 1 — CONTROL DE VARIABLES")
    print(control.to_string(index=False))

    print("\nCONTROL DE CASOS COMPLETOS")
    print(f"Registros de la base original: {len(df):,}")
    print(f"Registros completos para el modelo: {len(base_modelo):,}")
    print(f"Registros excluidos del ajuste: {len(df) - len(base_modelo):,}")

    if base_modelo.empty:
        raise ValueError("No quedan observaciones completas para el modelo 1.")

    print("\nDISTRIBUCIÓN DE Y EN LA BASE")
    print(base_modelo["Y"].value_counts().sort_index().to_string())


    # CONSTRUYE LA MATRIZ DE DISEÑO DEL MODELO 1
    
    X = construir_matriz_diseno(base_modelo=base_modelo,covariables=COVARIABLES_MODELO_1,preguntas_eda=PREGUNTAS_EDA, referencias=REFERENCIAS_MODELO_1)

    y_modelo = base_modelo["Y"]

    print("\nMODELO 1 — MATRIZ DE DISEÑO")

    print("Observaciones:", X.shape[0])
    print("Indicadores:", X.shape[1])

    print("\nCOLUMNAS GENERADAS")
    print(X.columns.tolist())

    print("\nCONTROL DE VALORES FALTANTES")
    print(X.isna().sum().sum())

    print("\nDISTRIBUCIÓN DE Y")
    print(y_modelo.value_counts().sort_index())


    #* -------------------------------------*
    #* ESTIMACIÓN DEL MODELO LOGÍSTICO 1     *
    #* -------------------------------------*

    print("\nMODELO 1 — ESTIMACIÓN LOGÍSTICA")

    resultado_modelo_1 = ajustar_modelo_logistico(X=X,y=y_modelo)

    print("\nRESUMEN DEL MODELO")

    print(resultado_modelo_1.summary())

    tabla_or = generar_tabla_odds_ratios(resultado_modelo_1)

    print("\nODDS RATIOS ")

    tabla_mostrar = tabla_or.copy()
    tabla_mostrar["Valor p"] = tabla_mostrar["Valor p"].apply(lambda p: "< 0,001" if p < 0.001 else f"{p:.4f}")

    print(tabla_mostrar.round(4).to_string(index=False))

    print("\nCONTROL DEL AJUSTE")
    print("Convergencia:",resultado_modelo_1.converged)
    print("Observaciones:",int(resultado_modelo_1.nobs))
    print("AIC:", round(resultado_modelo_1.aic, 2))


    #* -------------------------------------*
    #* ESTIMACIÓN DEL MODELO LOGÍSTICO 2     *
    #* -------------------------------------*

    print("\nMODELO 2 — CODIFICACIÓN ORDINAL")

    X_2 = construir_matriz_diseno_modelo_2(
        base_modelo=base_modelo,
        covariables=COVARIABLES_MODELO_2,
        preguntas_eda=PREGUNTAS_EDA,
        referencias=REFERENCIAS_MODELO_2,
        escalas_ordinales=ESCALAS_ORDINALES_MODELO_2,
        especiales_ordinales=ESPECIALES_ORDINALES_MODELO_2
    )

    print("\nMODELO 2 — MATRIZ DE DISEÑO")
    print("Observaciones:", X_2.shape[0])
    print("Indicadores y puntuaciones:", X_2.shape[1])
    print("Columnas:", X_2.columns.tolist())

    resultado_modelo_2 = ajustar_modelo_logistico(
        X=X_2,
        y=y_modelo
    )

    print("\nMODELO 2 — RESUMEN")
    print(resultado_modelo_2.summary())

    tabla_or_2 = generar_tabla_odds_ratios(
        resultado_modelo_2
    )

    print("\nMODELO 2 — ODDS RATIOS")

    tabla_mostrar_2 = tabla_or_2.copy()

    tabla_mostrar_2["Valor p"] = (
        tabla_mostrar_2["Valor p"].apply(
            lambda p: "< 0,001" if p < 0.001
            else f"{p:.4f}"
        )
    )

    print(
        tabla_mostrar_2.round(4).to_string(index=False)
    )


    # ---------------------------------------
    # COMPARACIÓN DE LOS DOS MODELOS
    # ---------------------------------------

    # comparacion = pd.DataFrame({
    #     "Modelo": [
    #         "Modelo 1 - Categórico",
    #         "Modelo 2 - Ordinal"
    #     ],
    #     "Observaciones": [
    #         int(resultado_modelo_1.nobs),
    #         int(resultado_modelo_2.nobs)
    #     ],
    #     "Parámetros": [
    #         len(resultado_modelo_1.params),
    #         len(resultado_modelo_2.params)
    #     ],
    #     "Convergencia": [
    #         resultado_modelo_1.converged,
    #         resultado_modelo_2.converged
    #     ],
    #     "Log-verosimilitud": [
    #         resultado_modelo_1.llf,
    #         resultado_modelo_2.llf
    #     ],
    #     "AIC": [
    #         resultado_modelo_1.aic,
    #         resultado_modelo_2.aic
    #     ]
    # })

    # print("\nCOMPARACIÓN MODELO 1 VS MODELO 2")
    # print(
    #     comparacion.round(4).to_string(index=False)
    # )


    # ---------------------------------------
    # MODELO 3 — REGRESIÓN LOGÍSTICA SIMPLE
    # ---------------------------------------

    print("\nMODELO 3 — MODELO SIMPLIFICADO")

    base_modelo_3, control_3 = preparar_base_modelo(
        df=df,
        y=y,
        covariables=COVARIABLES_MODELO_3,
        preguntas_eda=PREGUNTAS_EDA
    )

    X_3 = construir_matriz_diseno_modelo_2(
        base_modelo=base_modelo_3,
        covariables=COVARIABLES_MODELO_3,
        preguntas_eda=PREGUNTAS_EDA,
        referencias=REFERENCIAS_MODELO_3,
        escalas_ordinales=ESCALAS_ORDINALES_MODELO_3,
        especiales_ordinales=ESPECIALES_ORDINALES_MODELO_3
    )

    y_3 = base_modelo_3["Y"].astype(int)

    resultado_modelo_3 = ajustar_modelo_logistico(
        X=X_3,
        y=y_3
    )

    print("\nMATRIZ DE DISEÑO")
    print("Observaciones:", X_3.shape[0])
    print("Características:", X_3.columns.tolist())

    print("\nRESUMEN DEL MODELO 3")
    print(resultado_modelo_3.summary())

    print("\nODDS RATIOS DEL MODELO 3")

    tabla_or_3 = generar_tabla_odds_ratios(
        resultado_modelo_3
    )

    print(tabla_or_3.round(4).to_string(index=False))

    print("\nCONTROL DEL AJUSTE")
    print("Convergencia:", resultado_modelo_3.converged)
    print("AIC:", round(resultado_modelo_3.aic, 2))



if __name__ == "__main__":
    main()
