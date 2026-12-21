import pandas as pd
import numpy as np
import statsmodels.api as sm

def preparar_base_modelo(
    df: pd.DataFrame,
    y: pd.Series,
    covariables: list[str],
    preguntas_eda: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepara los casos completos usando las codificaciones del EDA"""
    if not df.index.equals(y.index):
        raise ValueError("Los índices de df e y deben coincidir.")

    faltantes = [variable for variable in covariables if variable not in df.columns]
    if faltantes:
        raise KeyError(f"No existen estas columnas en la base: {faltantes}")

    base = pd.DataFrame(index=df.index)
    respuesta = pd.to_numeric(y, errors="coerce")
    base["Y"] = respuesta.where(respuesta.isin([0, 1]))

    filas_control = [{
        "Variable": "Y (P43)",
        "Válidos": int(base["Y"].notna().sum()),
        "No clasificables": int(base["Y"].isna().sum()),
    }]

    for variable in covariables:
        if variable not in preguntas_eda:
            raise KeyError(f"Falta configurar {variable} en PREGUNTAS_EDA.")

        configuracion = preguntas_eda[variable]
        if "categoria" not in configuracion:
            raise KeyError(
                f"Falta la clave 'categoria' en PREGUNTAS_EDA['{variable}']. "
                "Revisa si se escribió 'categorias' en plural."
            )

        codigos_validos = list(configuracion["categoria"].keys())
        x = pd.to_numeric(df[variable], errors="coerce")
        base[variable] = x.where(x.isin(codigos_validos))

        filas_control.append({
            "Variable": variable,
            "Válidos": int(base[variable].notna().sum()),
            "No clasificables": int(base[variable].isna().sum()),
        })

    control = pd.DataFrame(filas_control)
    control["% válidos"] = (100 * control["Válidos"] / len(df)).round(2)

    # Excle solo de la base analítica a quienes no tienen todas las variables
    base_modelo = base.dropna(subset=["Y", *covariables]).copy()

    # En el modelo 1 todas las covariables son categorías codificadas con enteros.
    for variable in ["Y", *covariables]:
        base_modelo[variable] = base_modelo[variable].astype("int64")

    return base_modelo, control


def construir_matriz_diseno(base_modelo,covariables: list[str],preguntas_eda: dict,referencias: dict) :
   
    matrices = []

    for variable in covariables:

        codigos = list(preguntas_eda[variable]["categoria"].keys())

        referencia = referencias[variable]

        if referencia not in codigos:
            raise ValueError(f"Referencia inválida para {variable}")

        # Colocar primero la categoría de referencia
        orden = [referencia] + [
            codigo for codigo in codigos
            if codigo != referencia]

        # Respetar el orden explícito de categorías
        x = pd.Categorical(base_modelo[variable],categories=orden)

        # Generar indicadores; excluir la referencia
        indicadores = pd.get_dummies(
            x,
            prefix=variable,
            drop_first=True,
            dtype=int
        )

        indicadores.index = base_modelo.index

        matrices.append(indicadores)

    return pd.concat(matrices, axis=1)


def ajustar_modelo_logistico(X: pd.DataFrame,y: pd.Series):
 
    if not X.index.equals(y.index):
        raise ValueError("Los índices de X e y no coinciden.")

    # verifica valores faltantes
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Existen valores faltantes en X o y.")

    # verifica respuesta binaria
    if set(y.unique()) != {0, 1}:
        raise ValueError("La respuesta debe contener las clases 0 y 1.")

    # intercepto
    X_modelo = sm.add_constant(X.astype(float),has_constant="add")

    # rango de la matriz
    rango = np.linalg.matrix_rank(X_modelo.to_numpy())

    if rango < X_modelo.shape[1]:
        raise ValueError(
            "La matriz de diseño no tiene rango completo. "
            "Revisar indicadores y posibles dependencias "
            "lineales entre columnas."
        )

    # modelo GLM binomial-logit
    modelo = sm.GLM(endog=y.astype(int),exog=X_modelo,family=sm.families.Binomial(link=sm.families.links.Logit()))

    # Estimacion por máxima verosimilitud
    resultado = modelo.fit()

    return resultado


def generar_tabla_odds_ratios(resultado) -> pd.DataFrame:
    
    coeficientes = resultado.params.drop(
        index="const",
        errors="ignore"
    )

    intervalos = resultado.conf_int(
        alpha=0.05
    ).loc[coeficientes.index]

    tabla = pd.DataFrame({
        "Coeficiente": coeficientes,
        "OR ajustado": np.exp(coeficientes),
        "IC 95% inferior": np.exp(intervalos.iloc[:, 0]),
        "IC 95% superior": np.exp(intervalos.iloc[:, 1]),
        "Valor p": resultado.pvalues.loc[coeficientes.index]
    })

  
    tabla.index.name = "Indicador"

    return tabla.reset_index()



def construir_matriz_diseno_modelo_2(
    base_modelo: pd.DataFrame,
    covariables: list[str],
    preguntas_eda: dict,
    referencias: dict,
    escalas_ordinales: dict,
    especiales_ordinales: dict
) -> pd.DataFrame:
    """
    Construye una matriz de diseño mixta:
    - Puntuaciones ordinales para escalas ordenadas.
    - Indicadores independientes para respuestas especiales.
    - Dummies para variables que permanecen categóricas.
    """

    matrices = []

    for variable in covariables:

        # Variables que conservan codificación dummy
        if variable not in escalas_ordinales:

            indicadores = construir_matriz_diseno(
                base_modelo=base_modelo,
                covariables=[variable],
                preguntas_eda=preguntas_eda,
                referencias=referencias
            )

            matrices.append(indicadores)
            continue

        # Categorías de la escala ordinal
        escala = list(escalas_ordinales[variable])
        especiales = list(
            especiales_ordinales.get(variable, [])
        )

        codigos = set(
            preguntas_eda[variable]["categoria"].keys()
        )

        configurados = set(escala) | set(especiales)

        # Validar que ninguna categoría quede mal clasificada
        if (
            len(escala) < 2
            or len(escala) != len(set(escala))
            or set(escala) & set(especiales)
            or len(especiales) != len(set(especiales))
            or codigos != configurados
        ):
            raise ValueError(
                f"Revisar categorías de {variable}. "
                f"Códigos definidos: {sorted(codigos)}. "
                f"Escala: {escala}. "
                f"Especiales: {especiales}."
            )

        referencia = referencias[variable]

        if referencia not in escala:
            raise ValueError(
                f"La referencia de {variable} "
                "debe pertenecer a su escala ordinal."
            )

        # La referencia recibe puntuación 0
        posicion_referencia = escala.index(referencia)

        puntuaciones = {
            codigo: posicion - posicion_referencia
            for posicion, codigo in enumerate(escala)
        }

        matriz = pd.DataFrame(index=base_modelo.index)

        # Las respuestas especiales reciben puntuación 0,
        # y se diferencian mediante su propio indicador.
        matriz[f"{variable}_ordinal"] = (
            base_modelo[variable]
            .map(puntuaciones)
            .fillna(0)
            .astype(float)
        )

        for codigo in especiales:
            matriz[f"{variable}_especial_{codigo}"] = (
                base_modelo[variable] == codigo
            ).astype(int)

        matrices.append(matriz)

    return pd.concat(matrices, axis=1)



