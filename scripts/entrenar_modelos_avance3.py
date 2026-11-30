"""
Avance 3: Preparación de datos (sin áreas verdes) y entrenamiento de modelos
Curso: EIN092B Visualización de Datos
Proyecto: Relación entre Pobreza, Estructura Socio-Territorial y Tasa de Hurtos en la RM (2023)

Nota: Este script NO modifica ni sobrescribe los archivos originales con áreas verdes
(rm_comunas_2023.csv, comunas_rm_consolidado_2023.csv). Los datasets dedicados al enfoque
sin áreas verdes se crean solo si no existen o si se ejecuta con --rebuild:
  1. data/processed/rm_comunas_pobreza_2023.csv (52 comunas anuales, 0 nulos)
  2. data/processed/rm_panel_pobreza_hurtos_2023.csv (624 observaciones: 52 comunas x 12 meses)

Diseño experimental (variables socio-territoriales puras, sin áreas verdes ni rezagos):

  A) EVALUACIÓN TEMPORAL — "¿Cuánto explican la pobreza y el territorio en el último trimestre?"
     - Train: Enero a Septiembre 2023 (n = 468, 9 meses x 52 comunas).
     - Test:  Octubre a Diciembre 2023 (n = 156, 3 meses x 52 comunas).
     - Referencias base exigidas para comparación equivalente sobre Test:
       (i) predicción constante igual a la media de Y en entrenamiento;
       (ii) regresión lineal simple con una sola característica (% pobreza).
     - Random Forest regularizado con min_samples_leaf = 18 (mínimo 2 comunas completas por hoja)
       para evitar que memorice comunas individuales por su % de pobreza ("efecto RUT").

  B) GENERALIZACIÓN ENTRE COMUNAS — "¿La pobreza y la estructura territorial explican el nivel
     de hurtos de una comuna que el modelo nunca vio?"
     - GroupKFold (5 folds) agrupando por comuna: ninguna comuna aparece en train y test a la vez.

  Ablación: en ambos experimentos se reentrena el Random Forest SIN pct_pobreza para medir
  cuánto aporta realmente la pobreza.

Uso:
  python scripts/entrenar_modelos_avance3.py            # usa los CSV procesados existentes
  python scripts/entrenar_modelos_avance3.py --rebuild  # regenera los CSV procesados
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV, PredefinedSplit, cross_val_predict
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

TARGET = "tasa_mensual_100k"

# Variables estructurales: constantes dentro de cada comuna durante 2023
FEATURES_ESTRUCTURALES_NUM = ["pct_pobreza", "poblacion", "lat", "lon"]
FEATURES_CAT = ["sector", "clasificacion_zona"]

# Variables numéricas del modelo (100% variables socio-territoriales del proyecto, sin rezagos)
FEATURES_NUM_A = FEATURES_ESTRUCTURALES_NUM
FEATURES_NUM_B = FEATURES_ESTRUCTURALES_NUM

MES_INICIO_TRAIN = 1   # Enero a Septiembre (9 meses por comuna = 468 observaciones)
MES_FIN_TRAIN = 9
MIN_SAMPLES_LEAF_RF = 18  # Mínimo 18 filas (2 comunas completas de 9 meses) por hoja: elimina efecto "RUT"
MAX_DEPTH_RF = 4
RANDOM_STATE = 42


def preparar_datasets_sin_areas_verdes():
    """Crea los datasets limpios sin variables de áreas verdes a partir de los datos existentes."""
    df_orig = pd.read_csv(DATA_PROCESSED / "rm_comunas_2023.csv")
    df_mensual = pd.read_csv(DATA_PROCESSED / "rm_hurtos_mensuales_2023.csv")

    # 1. Dataset comunal anual sin áreas verdes (52 comunas completas, 0 nulos)
    cols_sin_av = [
        "cut",
        "comuna",
        "sector",
        "clasificacion_zona",
        "poblacion",
        "pct_pobreza",
        "hurtos_total",
        "tasa_hurtos_100k",
        "lat",
        "lon",
    ]
    df_comunas_pobreza = df_orig[cols_sin_av].copy()
    ruta_comunas = DATA_PROCESSED / "rm_comunas_pobreza_2023.csv"
    df_comunas_pobreza.to_csv(ruta_comunas, index=False)

    # 2. Dataset panel mensual sin áreas verdes (52 comunas x 12 meses = 624 filas)
    df_panel = df_mensual.merge(
        df_comunas_pobreza[["cut", "pct_pobreza", "clasificacion_zona", "lat", "lon"]],
        on="cut",
        how="left",
    )
    df_panel["tasa_mensual_100k"] = (
        (df_panel["hurtos"] / df_panel["poblacion"]) * 100000
    ).round(2)

    cols_panel = [
        "cut",
        "comuna",
        "sector",
        "clasificacion_zona",
        "fecha",
        "mes",
        "poblacion",
        "pct_pobreza",
        "lat",
        "lon",
        "hurtos",
        "tasa_mensual_100k",
    ]
    df_panel = df_panel[cols_panel].sort_values(["cut", "mes"]).reset_index(drop=True)
    ruta_panel = DATA_PROCESSED / "rm_panel_pobreza_hurtos_2023.csv"
    df_panel.to_csv(ruta_panel, index=False)

    return df_comunas_pobreza, df_panel, ruta_comunas, ruta_panel


def cargar_panel(rebuild: bool = False) -> pd.DataFrame:
    """Lee el panel procesado; lo regenera solo si no existe o si se pide explícitamente."""
    ruta_panel = DATA_PROCESSED / "rm_panel_pobreza_hurtos_2023.csv"
    ruta_comunas = DATA_PROCESSED / "rm_comunas_pobreza_2023.csv"
    if rebuild or not ruta_panel.exists() or not ruta_comunas.exists():
        df_comunas, df_panel, ruta_c, ruta_p = preparar_datasets_sin_areas_verdes()
        print("=== DATASETS REGENERADOS (SIN TOCAR LOS ORIGINALES DE ÁREAS VERDES) ===")
        print(f"  - Anual comunal : {ruta_c.name} ({df_comunas.shape[0]} filas, {df_comunas.isna().sum().sum()} nulos)")
        print(f"  - Panel mensual : {ruta_p.name} ({df_panel.shape[0]} filas, {df_panel.isna().sum().sum()} nulos)")
        return df_panel
    return pd.read_csv(ruta_panel)


def agregar_features(df_panel: pd.DataFrame) -> pd.DataFrame:
    """Agrega rezagos de la propia comuna (sin mirar el futuro)."""
    df = df_panel.sort_values(["cut", "mes"]).copy()
    g = df.groupby("cut")[TARGET]
    df["tasa_lag1"] = g.shift(1)
    # Promedio de TODOS los meses anteriores de la comuna (shift(1) evita usar el mes actual)
    df["tasa_media_previa"] = g.transform(lambda s: s.shift(1).expanding().mean())
    return df.reset_index(drop=True)


def _preprocesador(features_num, escalar: bool):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler() if escalar else "passthrough", features_num),
            (
                "cat",
                OneHotEncoder(drop="first" if escalar else None, handle_unknown="ignore", sparse_output=False),
                FEATURES_CAT,
            ),
        ]
    )


def construir_lineal(features_num):
    """Regresión Lineal Múltiple (escalado + One-Hot con drop='first')."""
    return Pipeline([("pre", _preprocesador(features_num, escalar=True)), ("mod", LinearRegression())])


def construir_rf(features_num, max_depth=5, min_samples_leaf=4, log_target: bool = False):
    """Random Forest (variables numéricas en escala original + One-Hot completo)."""
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    if log_target:
        rf = TransformedTargetRegressor(regressor=rf, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("pre", _preprocesador(features_num, escalar=False)), ("mod", rf)])


def mape_seguro(y_true, y_pred) -> float:
    """MAPE (%) sobre observaciones con y > 0 para evitar división por cero en comunas rurales."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_pred, dtype=float)
    mask = y_arr > 0
    return float(np.mean(np.abs((y_arr[mask] - p_arr[mask]) / y_arr[mask])) * 100.0)


def _metricas(nombre, tipo, y_tr, p_tr, y_te, p_te):
    fila = {"Modelo": nombre, "Tipo": tipo}
    if y_tr is not None:
        fila.update(
            MAE_Train=mean_absolute_error(y_tr, p_tr),
            RMSE_Train=root_mean_squared_error(y_tr, p_tr),
            MAPE_Train=mape_seguro(y_tr, p_tr),
            R2_Train=r2_score(y_tr, p_tr),
        )
    fila.update(
        MAE_Test=mean_absolute_error(y_te, p_te),
        RMSE_Test=root_mean_squared_error(y_te, p_te),
        MAPE_Test=mape_seguro(y_te, p_te),
        R2_Test=r2_score(y_te, p_te),
    )
    return fila


def ajustar_hiperparametros_rf(X_train, y_train, meses_train, features_num):
    """Elige max_depth y min_samples_leaf con un fold temporal (validar en meses 8-9, min_samples_leaf >= 4)."""
    test_fold = np.where(np.isin(meses_train, MESES_VALIDACION), 0, -1)
    grid = GridSearchCV(
        construir_rf(features_num),
        param_grid={"mod__max_depth": [3, 5, 8], "mod__min_samples_leaf": [4, 8, 12]},
        cv=PredefinedSplit(test_fold),
        scoring="neg_mean_absolute_error",
        refit=False,
    )
    grid.fit(X_train, y_train)
    return {k.replace("mod__", ""): v for k, v in grid.best_params_.items()}


def ajustar_hiperparametros_rf_comunas(X, y, grupos, features_num):
    """Elige max_depth y min_samples_leaf en Exp B con GroupKFold por comuna (24-48 filas = 2-4 comunas por hoja)."""
    grid = GridSearchCV(
        construir_rf(features_num),
        param_grid={"mod__max_depth": [2, 3, 4, 5], "mod__min_samples_leaf": [24, 36, 48]},
        cv=GroupKFold(n_splits=5),
        scoring="neg_mean_absolute_error",
        refit=False,
    )
    grid.fit(X, y, groups=grupos)
    return {k.replace("mod__", ""): v for k, v in grid.best_params_.items()}


def experimento_a_pronostico(df: pd.DataFrame):
    """
    Evaluación principal (SOLO variables socio-territoriales, sin rezagos):
      Train: Ene–Sep 2023 (n = 468, 9 meses x 52 comunas)
      Test:  Oct–Dic 2023 (n = 156, 3 meses x 52 comunas)
      Random Forest regularizado con min_samples_leaf = 18 (mínimo 2 comunas por hoja)
      para impedir que memorice comunas individuales por su % de pobreza ("efecto RUT").
    """
    train_mask = df["mes"].between(MES_INICIO_TRAIN, MES_FIN_TRAIN)
    test_mask = df["mes"] > MES_FIN_TRAIN
    cols = FEATURES_NUM_A + FEATURES_CAT

    X_train, y_train = df.loc[train_mask, cols], df.loc[train_mask, TARGET]
    X_test, y_test = df.loc[test_mask, cols], df.loc[test_mask, TARGET]

    mejores = {"max_depth": MAX_DEPTH_RF, "min_samples_leaf": MIN_SAMPLES_LEAF_RF}

    # Referencias simples exigidas para comparación equivalente (media de train y regresión de 1 variable)
    modelo_media = DummyRegressor(strategy="mean").fit(X_train, y_train)
    modelo_simple = Pipeline([("pre", StandardScaler()), ("mod", LinearRegression())]).fit(
        df.loc[train_mask, ["pct_pobreza"]], y_train
    )

    modelo_lineal = construir_lineal(FEATURES_NUM_A).fit(X_train, y_train)
    modelo_rf = construir_rf(FEATURES_NUM_A, **mejores).fit(X_train, y_train)

    # Ablación: mismo Random Forest sin pct_pobreza
    feats_sin_pob = [c for c in FEATURES_NUM_A if c != "pct_pobreza"]
    rf_sin_pob = construir_rf(feats_sin_pob, **mejores).fit(df.loc[train_mask, feats_sin_pob + FEATURES_CAT], y_train)

    resultados = [
        _metricas("Referencia: media de entrenamiento", "Baseline",
                  y_train, modelo_media.predict(X_train), y_test, modelo_media.predict(X_test)),
        _metricas("Referencia: regresión simple (% pobreza)", "Baseline",
                  y_train, modelo_simple.predict(df.loc[train_mask, ["pct_pobreza"]]),
                  y_test, modelo_simple.predict(df.loc[test_mask, ["pct_pobreza"]])),
        _metricas("Regresión Lineal Múltiple", "Candidato",
                  y_train, modelo_lineal.predict(X_train), y_test, modelo_lineal.predict(X_test)),
        _metricas("Random Forest Regressor", "Candidato",
                  y_train, modelo_rf.predict(X_train), y_test, modelo_rf.predict(X_test)),
        _metricas("Random Forest SIN pct_pobreza", "Ablación",
                  y_train, rf_sin_pob.predict(df.loc[train_mask, feats_sin_pob + FEATURES_CAT]),
                  y_test, rf_sin_pob.predict(df.loc[test_mask, feats_sin_pob + FEATURES_CAT])),
    ]
    df_metricas = pd.DataFrame(resultados)

    # Modelo ganador: el candidato con menor MAE en test
    candidatos = df_metricas[df_metricas["Tipo"] == "Candidato"]
    nombre_ganador = candidatos.loc[candidatos["MAE_Test"].idxmin(), "Modelo"]
    clave_ganador = "rf" if nombre_ganador.startswith("Random") else "lineal"

    df_test_eval = df.loc[test_mask, ["cut", "comuna", "sector", "fecha", "mes", "pct_pobreza", TARGET]].copy()
    df_test_eval["pred_media"] = modelo_media.predict(X_test).round(2)
    df_test_eval["pred_reg_simple"] = modelo_simple.predict(df.loc[test_mask, ["pct_pobreza"]]).round(2)
    df_test_eval["pred_lineal"] = modelo_lineal.predict(X_test).round(2)
    df_test_eval["pred_rf"] = modelo_rf.predict(X_test).round(2)
    df_test_eval["pred_ganador"] = df_test_eval[f"pred_{clave_ganador}"]
    df_test_eval["residuo_ganador"] = (df_test_eval[TARGET] - df_test_eval["pred_ganador"]).round(2)
    df_test_eval["error_abs_ganador"] = df_test_eval["residuo_ganador"].abs()

    info = {
        "ganador": nombre_ganador,
        "clave_ganador": clave_ganador,
        "hiperparametros_rf": mejores,
        "y_train_mean": float(y_train.mean()),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_test_ceros": int((y_test == 0).sum()),
    }
    return df_metricas, df_test_eval, modelo_lineal, modelo_rf, info


def experimento_b_generalizacion(df: pd.DataFrame):
    """
    Experimento B: ¿la estructura socio-territorial predice comunas NO vistas?
    GroupKFold (5 folds) por comuna sobre los 12 meses (n = 624).
    """
    gkf = GroupKFold(n_splits=5)
    grupos = df["cut"]
    y = df[TARGET]
    cols_b = FEATURES_NUM_B + FEATURES_CAT
    feats_sin_pob = [c for c in FEATURES_NUM_B if c != "pct_pobreza"]

    mejores_b = ajustar_hiperparametros_rf_comunas(df[cols_b], y, grupos, FEATURES_NUM_B)

    modelos = [
        ("Baseline: media global de las otras comunas", "Baseline",
         DummyRegressor(strategy="mean"), FEATURES_NUM_B),
        ("Regresión Lineal: solo % pobreza", "Candidato",
         Pipeline([("pre", StandardScaler()), ("mod", LinearRegression())]), ["pct_pobreza"]),
        ("Regresión Lineal Múltiple", "Candidato", construir_lineal(FEATURES_NUM_B), cols_b),
        ("Random Forest Regressor", "Candidato", construir_rf(FEATURES_NUM_B, **mejores_b), cols_b),
        ("Random Forest (log target)", "Candidato", construir_rf(FEATURES_NUM_B, **mejores_b, log_target=True), cols_b),
        ("Random Forest SIN pct_pobreza", "Ablación", construir_rf(feats_sin_pob, **mejores_b),
         feats_sin_pob + FEATURES_CAT),
    ]

    resultados = []
    df_pred = df[["cut", "comuna", "sector", "mes", "pct_pobreza", TARGET]].copy()
    for nombre, tipo, modelo, cols in modelos:
        pred = cross_val_predict(modelo, df[cols], y, groups=grupos, cv=gkf)
        resultados.append(_metricas(nombre, tipo, None, None, y, pred))
        df_pred[f"pred_{nombre}"] = pred.round(2)

    df_metricas = pd.DataFrame(resultados).rename(
        columns={"MAE_Test": "MAE_CV", "RMSE_Test": "RMSE_CV", "MAPE_Test": "MAPE_CV", "R2_Test": "R2_CV"}
    )
    return df_metricas, df_pred, mejores_b


def nombres_features(pipeline, features_num):
    """Nombres de columnas después del preprocesamiento (para SHAP e importancias)."""
    ohe = pipeline.named_steps["pre"].named_transformers_["cat"]
    return list(features_num) + list(ohe.get_feature_names_out(FEATURES_CAT))


def entrenar_y_evaluar_modelos(df_panel: pd.DataFrame):
    """Ejecuta ambos experimentos y devuelve todo lo necesario para guardar y graficar."""
    df = agregar_features(df_panel)
    met_a, test_eval, mod_lin, mod_rf, info = experimento_a_pronostico(df)
    met_b, pred_cv, mejores_b = experimento_b_generalizacion(df)
    info["hiperparametros_rf_b"] = mejores_b
    return df, met_a, test_eval, mod_lin, mod_rf, info, met_b, pred_cv


if __name__ == "__main__":
    df_panel = cargar_panel(rebuild="--rebuild" in sys.argv)
    df, met_a, test_eval, mod_lin, mod_rf, info, met_b, pred_cv = entrenar_y_evaluar_modelos(df_panel)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(mod_lin, MODELS_DIR / "modelo_lineal.joblib")
    joblib.dump(mod_rf, MODELS_DIR / "modelo_random_forest.joblib")
    joblib.dump(info, MODELS_DIR / "info_modelo_ganador.joblib")
    met_a.round(4).to_csv(MODELS_DIR / "metricas_comparacion.csv", index=False)
    met_b.round(4).to_csv(MODELS_DIR / "metricas_generalizacion_comunas.csv", index=False)
    test_eval.to_csv(MODELS_DIR / "predicciones_test.csv", index=False)
    pred_cv.to_csv(MODELS_DIR / "predicciones_cv_comunas.csv", index=False)

    importancias = pd.Series(
        mod_rf.named_steps["mod"].feature_importances_, index=nombres_features(mod_rf, FEATURES_NUM_A)
    ).sort_values(ascending=False)
    importancias.rename("importancia").rename_axis("variable").reset_index().round(4).to_csv(
        MODELS_DIR / "importancia_variables_rf.csv", index=False
    )

    fmt = lambda x: f"{x:.3f}"
    print(f"\n=== A. EVALUACIÓN TEMPORAL (TRAIN: Ene-Sep [n={info['n_train']}] | TEST: Oct-Dic [n={info['n_test']}]) ===")
    print(met_a.to_string(index=False, float_format=fmt))
    print(f"\n  Hiperparámetros RF: {info['hiperparametros_rf']} | MAPE excluye {info['n_test_ceros']} registros con y=0 en Test")
    print(f"  Modelo ganador (menor MAE test entre candidatos): {info['ganador']}")

    print("\n=== B. GENERALIZACIÓN A COMUNAS NO VISTAS (GroupKFold por comuna, n=624) ===")
    print(met_b.to_string(index=False, float_format=fmt))

    print("\n=== IMPORTANCIA DE VARIABLES EN RANDOM FOREST (EXPERIMENTO A) ===")
    for col, val in importancias.items():
        print(f"  {col:<35}: {val:.3f} ({val*100:.1f}%)")

    print("\n=== RESIDUO MEDIO DEL GANADOR POR MES (TEST) ===")
    print(test_eval.groupby("mes")["residuo_ganador"].mean().round(2).to_string())

    print("\n=== CASOS DE TEST CON MENOR ERROR (ACIERTOS) ===")
    print(test_eval.sort_values("error_abs_ganador").head(5).to_string(index=False))
    print("\n=== CASOS DE TEST CON MAYOR ERROR (RESIDUOS ALTOS) ===")
    print(test_eval.sort_values("error_abs_ganador", ascending=False).head(5).to_string(index=False))
