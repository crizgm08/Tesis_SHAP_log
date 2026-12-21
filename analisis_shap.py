
import numpy as np
import pandas as pd
import statsmodels.api as sm
import shap
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score,brier_score_loss,log_loss)
from funciones_ana import (PREGUNTAS_EDA,construir_y_p43)

from funciones_modelos import (preparar_base_modelo,construir_matriz_diseno,ajustar_modelo_logistico,construir_matriz_diseno_modelo_2)
from modelos_logisticos import (RUTA_BASE,COVARIABLES_MODELO_1,REFERENCIAS_MODELO_1,COVARIABLES_MODELO_2,REFERENCIAS_MODELO_2,ESCALAS_ORDINALES_MODELO_2,ESPECIALES_ORDINALES_MODELO_2,
                                COVARIABLES_MODELO_3,REFERENCIAS_MODELO_3,ESCALAS_ORDINALES_MODELO_3,ESPECIALES_ORDINALES_MODELO_3)


SEMILLA = 44

MODELO_A_EXPLICAR = 3

def obtener_probabilidades(resultado, X):
    """
    Obtiene las probabilidades predichas por el GLM.
    Conserva el orden de las columnas del modelo ajustado.
    """

    X_modelo = sm.add_constant(
        X.astype(float),
        has_constant="add"
    )

    X_modelo = X_modelo[
        resultado.model.exog_names
    ]

    probabilidades = resultado.predict(X_modelo)

    return np.asarray(probabilidades, dtype=float)


def evaluar_predicciones(y_real, probabilidades):
    """
    Calcula las métricas predictivas para una
    respuesta binaria.
    """

    return {
        "AUC-ROC": roc_auc_score(
            y_real, probabilidades
        ),
        "Brier Score": brier_score_loss(
            y_real, probabilidades
        ),
        "Log Loss": log_loss(
            y_real, probabilidades
        )
    }


def main():
    
    # ---------------------------------------
    # 1. PREPARACIÓN DE LA BASE
    # ---------------------------------------

    if not RUTA_BASE.exists():
        raise FileNotFoundError(
            f"No se encontró la base: {RUTA_BASE}"
        )

    df = pd.read_excel(RUTA_BASE)

    y = construir_y_p43(df)

    # Seleccionar configuración del modelo
    if MODELO_A_EXPLICAR == 1:
        covariables = COVARIABLES_MODELO_1
        referencias = REFERENCIAS_MODELO_1

    elif MODELO_A_EXPLICAR == 2:
        covariables = COVARIABLES_MODELO_2
        referencias = REFERENCIAS_MODELO_2

    elif MODELO_A_EXPLICAR == 3:
        covariables = COVARIABLES_MODELO_3
        referencias = REFERENCIAS_MODELO_3

    else:
        raise ValueError("El modelo seleccionado debe ser 1, 2 o 3.")

    # Preparar la base analítica
    base_modelo, control = preparar_base_modelo(df=df,y=y,covariables=covariables,preguntas_eda=PREGUNTAS_EDA)
  
    # Construcción de matriz según el modelo

    
    # ---------------------------------------
    # CONSTRUCCIÓN DE LA MATRIZ DE DISEÑO
    # ---------------------------------------

    if MODELO_A_EXPLICAR == 1:

        X = construir_matriz_diseno(
            base_modelo=base_modelo,
            covariables=covariables,
            preguntas_eda=PREGUNTAS_EDA,
            referencias=referencias
        )

    elif MODELO_A_EXPLICAR == 2:

        X = construir_matriz_diseno_modelo_2(
            base_modelo=base_modelo,
            covariables=covariables,
            preguntas_eda=PREGUNTAS_EDA,
            referencias=referencias,
            escalas_ordinales=ESCALAS_ORDINALES_MODELO_2,
            especiales_ordinales=ESPECIALES_ORDINALES_MODELO_2
        )

    elif MODELO_A_EXPLICAR == 3:

        X = construir_matriz_diseno_modelo_2(
            base_modelo=base_modelo,
            covariables=covariables,
            preguntas_eda=PREGUNTAS_EDA,
            referencias=referencias,
            escalas_ordinales=ESCALAS_ORDINALES_MODELO_3,
            especiales_ordinales=ESPECIALES_ORDINALES_MODELO_3
        )

    y_modelo = base_modelo["Y"].astype(int)

    print(f"\nBASE ANALÍTICA — MODELO {MODELO_A_EXPLICAR}")
    print("Observaciones:", len(base_modelo))
    print("Columnas predictoras:", X.shape[1])
    print("Columnas generadas:", X.columns.tolist())


    # ---------------------------------------
    # 2. ENTRENAMIENTO Y PRUEBA
    # ---------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_modelo,
        test_size=0.20,
        random_state=SEMILLA,
        stratify=y_modelo
    )

    print("\nDISTRIBUCIÓN DE MUESTRAS")

    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    print(
        "Prevalencia entrenamiento:",
        round(y_train.mean(), 4)
    )

    print(
        "Prevalencia prueba:",
        round(y_test.mean(), 4)
    )


    # ---------------------------------------
    # 3. AJUSTE DEL MODELO
    # ---------------------------------------

    resultado = ajustar_modelo_logistico(
        X=X_train,
        y=y_train
    )

    print("\nAJUSTE")
    print("Convergencia:", resultado.converged)
    print("Parámetros:", len(resultado.params))

    
# --------------------------------------------------
# TABLA DE COEFICIENTES DEL MODELO ENTRENADO PARA SHAP
# --------------------------------------------------

    if MODELO_A_EXPLICAR == 3:

        # Coeficientes y errores estándar
        coeficientes = resultado.params
        errores = resultado.bse

        # Intervalos de confianza al 95 % en escala logit
        ic_beta = resultado.conf_int(alpha=0.05)

        # Construir tabla
        tabla_modelo_3 = pd.DataFrame({
            "Variable": coeficientes.index,
            "Coef.": coeficientes.to_numpy(),
            "EE": errores.to_numpy(),
            "OR ajustado": np.exp(coeficientes.to_numpy()),
            "IC 95 % del OR": [
                f"[{np.exp(inferior):.4f}; {np.exp(superior):.4f}]"
                for inferior, superior in ic_beta.to_numpy()
            ]
        })

        # Excluir intercepto de la tabla de covariables
        tabla_modelo_3 = tabla_modelo_3[
            tabla_modelo_3["Variable"] != "const"
        ].copy()

        # Mejorar nombres
        tabla_modelo_3["Variable"] = tabla_modelo_3[
            "Variable"
        ].replace({
            "P88a_ordinal": "P88a",
            "CURSO_ordinal": "CURSO"
        })

        # Redondear resultados
        columnas_numericas = ["Coef.", "EE", "OR ajustado"]

        tabla_modelo_3[columnas_numericas] = (
            tabla_modelo_3[columnas_numericas].round(4)
        )

        print("\nCOEFICIENTES DEL MODELO 3 ENTRENADO")
        print(tabla_modelo_3.to_string(index=False))

    # ---------------------------------------
    # 4. PREDICCIONES
    # ---------------------------------------

    p_train = obtener_probabilidades(
        resultado,
        X_train
    )

    p_test = obtener_probabilidades(
        resultado,
        X_test
    )


    # ---------------------------------------
    # 5. MODELO NULO DE REFERENCIA
    # ---------------------------------------

    # Predice para todos la prevalencia
    # observada en entrenamiento.

    prevalencia_train = y_train.mean()

    p_nulo = np.full(
        len(y_test),
        prevalencia_train
    )


    # ---------------------------------------
    # 6. EVALUACIÓN PREDICTIVA
    # ---------------------------------------

    resultados = pd.DataFrame({
        "Entrenamiento": evaluar_predicciones(
            y_train, p_train
        ),
        "Prueba": evaluar_predicciones(
            y_test, p_test
        ),
        "Modelo nulo": evaluar_predicciones(
            y_test, p_nulo
        )
    }).T

    print("\nEVALUACIÓN PREDICTIVA — MODELO 1")

    print(
        resultados.round(4).to_string()
    )

    # ---------------------------------------
    # 7. PRIMEROS RESULTADOS SHAP
    # ---------------------------------------

    print("\nPRIMEROS RESULTADOS SHAP")

    # Coeficientes en el mismo orden de X_train
    coeficientes = resultado.params.reindex(
        X_train.columns
    ).to_numpy()

    intercepto = float(resultado.params["const"])

    # Muestra de referencia tomada de entrenamiento
    X_background = X_train.sample(
        n=min(500, len(X_train)),
        random_state=SEMILLA
    )

    # Tratar las características como independientes
    masker = shap.maskers.Independent(
        X_background,
        max_samples=len(X_background)
    )

    # Construcción del explicador
    explainer = shap.LinearExplainer(
        (coeficientes, intercepto),
        masker
    )

    # Explicar las primeras 1.000 observaciones de prueba
    X_explicar = X_test.iloc[:1000].copy()

    valores_shap = explainer(X_explicar)
    
    # ---------------------------------------
    # IMPORTANCIA GLOBAL MEDIA ABSOLUTA SHAP
    # ---------------------------------------

    # Calcular la media de los valores SHAP absolutos
    importancia_global = np.abs(
        valores_shap.values
    ).mean(axis=0)

    # Crear tabla con una fila por característica
    tabla_importancia = pd.DataFrame({
        "Variable": X_explicar.columns,
        "Importancia global (logit)": importancia_global
    })

    # Ordenar de mayor a menor importancia
    tabla_importancia = tabla_importancia.sort_values(
        by="Importancia global (logit)",
        ascending=False
    ).reset_index(drop=True)

    # Mostrar resultados en la terminal
    print(
        f"\nIMPORTANCIA GLOBAL SHAP — MODELO {MODELO_A_EXPLICAR}"
    )

    print(
        f"Observaciones explicadas: {len(X_explicar)}"
    )

    print(
        tabla_importancia.round(4).to_string(index=False)
    )

    # Exportar los valores para utilizarlos en la tesis
    tabla_importancia.to_csv(
        f"importancia_global_shap_modelo_{MODELO_A_EXPLICAR}.csv",
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )
        
    # Explicar las primeras 1.000 observaciones de prueba
    X_explicar = X_test.iloc[:1000].copy()

    valores_shap = explainer(X_explicar)

    # ---------------------------------------
    # 7.1 COMPROBACIÓN MANUAL — MODELO 3
    # ---------------------------------------

    if MODELO_A_EXPLICAR == 3:

        print("\nCOEFICIENTES DEL MODELO ENTRENADO")
        print(resultado.params)

        print("\nMEDIAS DEL BACKGROUND")
        print(X_background.mean())

        print("\nVALORES DEL PRIMER ESTUDIANTE")
        print(X_explicar.iloc[0])

        print("\nVALORES SHAP DEL PRIMER ESTUDIANTE")

        for j, variable in enumerate(X_explicar.columns):

            beta = resultado.params[variable]
            x_i = X_explicar.iloc[0][variable]
            media = X_background[variable].mean()

            phi_manual = beta * (x_i - media)
            phi_shap = valores_shap.values[0, j]

            print(
                f"{variable}: "
                f"manual={phi_manual:.6f}, "
                f"SHAP={phi_shap:.6f}"
            )

    # ---------------------------------------
    # CONTINUACIÓN DEL CÓDIGO ORIGINAL
    # ---------------------------------------

    print("Shape:", valores_shap.values.shape)

    phi_0 = float(
        np.asarray(valores_shap.base_values).flat[0]
    )

    print("Base value (phi_0):", round(phi_0, 6))

    # Aquí continúa el resto de tu código original.

    print("Shape:", valores_shap.values.shape)

    phi_0 = float(
        np.asarray(valores_shap.base_values).flat[0]
    )

    print("Base value (phi_0):", round(phi_0, 6))

    # Comprobación manual del valor base
    phi_0_manual = intercepto + np.dot(
        X_background.mean().to_numpy(),
        coeficientes
    )

    print(
        "Base value calculado manualmente:",
        round(phi_0_manual, 6)
    )

    # Reconstrucción en escala log-odds
    logits_shap = (
        valores_shap.base_values
        + valores_shap.values.sum(axis=1)
    )

    # Transformar los logits a probabilidades
    probabilidades_shap = expit(logits_shap)

    # Predicciones originales de statsmodels
    probabilidades_modelo = obtener_probabilidades(
        resultado,
        X_explicar
    )

    diferencia_maxima = np.max(
        np.abs(
            probabilidades_shap
            - probabilidades_modelo
        )
    )

    print(
        "Máxima diferencia de reconstrucción:",
        diferencia_maxima
    )

    print(
        "Probabilidad primera observación:",
        round(probabilidades_modelo[0], 6)
    )


    # ---------------------------------------
    # 8. PRIMER WATERFALL PLOT
    # ---------------------------------------

    import matplotlib.pyplot as plt

    # Primera observación del conjunto explicado
    shap.plots.waterfall(
        valores_shap[0],
        max_display=15,
        show=False
    )

    plt.title(
        "Explicación SHAP individual"
    )

    plt.tight_layout()
    plt.show()


    
    # ---------------------------------------
    # 9. IMPORTANCIA GLOBAL SHAP
    # ---------------------------------------

    shap.summary_plot(
        valores_shap.values,
        X_explicar,
        plot_type="bar",
        max_display=15,
        show=False
    )

    plt.title(
        f"Modelo {MODELO_A_EXPLICAR} — Importancia global SHAP"
    )

    plt.tight_layout()
    plt.show()

    
    # ---------------------------------------
    # 10. INTERPRETACIÓN GLOBAL: BEESWARM
    # ---------------------------------------

    print(
        f"\nBEESWARM SHAP — MODELO {MODELO_A_EXPLICAR}"
    )

    shap.plots.beeswarm(
        valores_shap,
        max_display=15,  ###aqui limito las constribuciones que quiero que me muestre
        plot_size=(10, 7),
        show=False
    )

    plt.title(
        f"Distribución global SHAP"
    )

    plt.tight_layout()
    plt.show()


    # ---------------------------------------
    # PERFIL DE LA PRIMERA OBSERVACIÓN
    # ---------------------------------------

    indice_estudiante = X_explicar.index[0]

    print(
        f"\nPERFIL DE LA OBSERVACIÓN — MODELO {MODELO_A_EXPLICAR}"
    )

    # Respuestas originales del estudiante
    print("\nRESPUESTAS ORIGINALES")

    for variable in covariables:

        codigo = int(
            base_modelo.loc[indice_estudiante, variable]
        )

        respuesta = PREGUNTAS_EDA[variable]["categoria"].get(
            codigo,
            "Sin descripción"
        )

        print(f"{variable}: {codigo} — {respuesta}")

    # Mostrar cómo ingresaron las variables al modelo
    if MODELO_A_EXPLICAR in (2, 3):

        print(
            f"\nCODIFICACIÓN UTILIZADA EN EL MODELO {MODELO_A_EXPLICAR}"
        )

        print(
            X_explicar.loc[indice_estudiante].to_string()
        )

if __name__ == "__main__":
    main()
