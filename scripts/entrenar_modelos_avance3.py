"""
Avance 3: Preparación de datos (sin áreas verdes) y entrenamiento de modelos
Curso: EIN092B Visualización de Datos
Proyecto: Relación entre Pobreza, Estructura Socio-Territorial y Tasa de Hurtos en la RM (2023)

Nota: Este script NO modifica ni sobrescribe los archivos originales con áreas verdes
(rm_comunas_2023.csv, comunas_rm_consolidado_2023.csv). Crea archivos nuevos dedicados
al enfoque refinado sin áreas verdes:
  1. data/processed/rm_comunas_pobreza_2023.csv (52 comunas anuales, 0 nulos)
  2. data/processed/rm_panel_pobreza_hurtos_2023.csv (624 observaciones: 52 comunas x 12 meses)
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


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


def entrenar_y_evaluar_modelos(df_panel: pd.DataFrame):
    """
    Entrena y compara dos familias de modelos distintas:
      1. Regresión Lineal Múltiple (modelo lineal paramétrico - baseline)
      2. Random Forest Regressor (ensamble no lineal de árboles de decisión)

    Partición temporal válida (sin fuga de datos):
      - Train: Enero a Septiembre 2023 (mes <= 9, n = 468 observaciones)
      - Test:  Octubre a Diciembre 2023 (mes >= 10, n = 156 observaciones)
    """
    features_num = ["pct_pobreza", "poblacion", "lat", "lon", "mes"]
    features_cat = ["sector", "clasificacion_zona"]
    target = "tasa_mensual_100k"

    train_mask = df_panel["mes"] <= 9
    test_mask = df_panel["mes"] >= 10

    X_train = df_panel.loc[train_mask, features_num + features_cat]
    y_train = df_panel.loc[train_mask, target]
    X_test = df_panel.loc[test_mask, features_num + features_cat]
    y_test = df_panel.loc[test_mask, target]

    # Preprocesador para Regresión Lineal (escalado + One-Hot con drop='first')
    pre_lineal = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), features_num),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                features_cat,
            ),
        ]
    )

    # Preprocesador para Random Forest (variables numéricas en su escala original + One-Hot)
    pre_rf = ColumnTransformer(
        transformers=[
            ("num", "passthrough", features_num),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                features_cat,
            ),
        ]
    )

    modelo_lineal = Pipeline(
        [
            ("pre", pre_lineal),
            ("mod", LinearRegression()),
        ]
    )

    modelo_rf = Pipeline(
        [
            ("pre", pre_rf),
            (
                "mod",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=5,
                    min_samples_leaf=4,
                    random_state=42,
                ),
            ),
        ]
    )

    modelo_lineal.fit(X_train, y_train)
    modelo_rf.fit(X_train, y_train)

    resultados = []
    for nombre, mod in [
        ("Regresión Lineal Múltiple", modelo_lineal),
        ("Random Forest Regressor", modelo_rf),
    ]:
        pred_tr = mod.predict(X_train)
        pred_te = mod.predict(X_test)
        resultados.append(
            {
                "Modelo": nombre,
                "MAE_Train": mean_absolute_error(y_train, pred_tr),
                "RMSE_Train": root_mean_squared_error(y_train, pred_tr),
                "R2_Train": r2_score(y_train, pred_tr),
                "MAE_Test": mean_absolute_error(y_test, pred_te),
                "RMSE_Test": root_mean_squared_error(y_test, pred_te),
                "R2_Test": r2_score(y_test, pred_te),
            }
        )

    df_metricas = pd.DataFrame(resultados)

    # Analizar predicciones del modelo ganador (Random Forest) en Test
    df_test_eval = df_panel.loc[test_mask, ["comuna", "sector", "fecha", "mes", "pct_pobreza", "tasa_mensual_100k"]].copy()
    df_test_eval["pred_lineal"] = modelo_lineal.predict(X_test).round(2)
    df_test_eval["pred_rf"] = modelo_rf.predict(X_test).round(2)
    df_test_eval["residuo_rf"] = (df_test_eval["tasa_mensual_100k"] - df_test_eval["pred_rf"]).round(2)
    df_test_eval["error_abs_rf"] = df_test_eval["residuo_rf"].abs().round(2)

    return df_metricas, df_test_eval, modelo_lineal, modelo_rf, features_num, features_cat


if __name__ == "__main__":
    df_comunas, df_panel, ruta_c, ruta_p = preparar_datasets_sin_areas_verdes()
    print("=== 1. DATASETS CREADOS (SIN TOCAR LOS ORIGINALES DE ÁREAS VERDES) ===")
    print(f"  - Anual comunal : {ruta_c.name} ({df_comunas.shape[0]} filas, {df_comunas.shape[1]} columnas, {df_comunas.isna().sum().sum()} nulos)")
    print(f"  - Panel mensual : {ruta_p.name} ({df_panel.shape[0]} filas, {df_panel.shape[1]} columnas, {df_panel.isna().sum().sum()} nulos)")

    df_metricas, df_test_eval, modelo_lin, modelo_rf, num_cols, cat_cols = entrenar_y_evaluar_modelos(df_panel)

    # Guardar modelos y tablas de resultados en la carpeta models/
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo_lin, MODELS_DIR / "modelo_lineal.joblib")
    joblib.dump(modelo_rf, MODELS_DIR / "modelo_random_forest.joblib")
    df_metricas.round(4).to_csv(MODELS_DIR / "metricas_comparacion.csv", index=False)
    df_test_eval.to_csv(MODELS_DIR / "predicciones_test.csv", index=False)

    ohe_cols = list(modelo_rf.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_cols))
    importancias = pd.Series(modelo_rf.named_steps["mod"].feature_importances_, index=num_cols + ohe_cols).sort_values(ascending=False)
    importancias.reset_index().rename(columns={"index": "variable", 0: "importancia"}).round(4).to_csv(
        MODELS_DIR / "importancia_variables_rf.csv", index=False
    )

    print("\n=== 2. COMPARACIÓN DE RENDIMIENTO (TRAIN: Ene-Sep [n=468] | TEST: Oct-Dic [n=156]) ===")
    print(df_metricas.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== 3. IMPORTANCIA DE VARIABLES EN RANDOM FOREST ===")
    for col, val in importancias.items():
        print(f"  {col:<35}: {val:.3f} ({val*100:.1f}%)")

    print("\n=== 4. CASOS DE TEST CON MENOR ERROR (ACIERTOS) ===")
    print(df_test_eval.sort_values("error_abs_rf").head(5).to_string(index=False))

    print("\n=== 5. CASOS DE TEST CON MAYOR ERROR (RESIDUOS ALTOS) ===")
    print(df_test_eval.sort_values("error_abs_rf", ascending=False).head(5).to_string(index=False))
