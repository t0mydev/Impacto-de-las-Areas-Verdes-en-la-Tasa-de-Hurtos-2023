"""
Avance 3: Generación de gráficos de rendimiento, errores y explicabilidad SHAP
Curso: EIN092B Visualización de Datos
Proyecto: Relación entre Pobreza, Estructura Socio-Territorial y Tasa de Hurtos en la RM (2023)

Requiere haber ejecutado antes scripts/entrenar_modelos_avance3.py.

Genera en figures/avance3/ los gráficos exigidos por la rúbrica:
  1. 1_eda_pobreza_vs_hurtos.png       (Criterio 2: Recapitulación EDA - Pobreza vs Hurtos en 52 comunas)
  2. 2_real_vs_predicho.png            (Criterio 5: Real vs Predicho, baseline vs modelos, por mes)
  3. 3_grafico_residuos.png            (Criterio 5: Residuos vs Predicho y residuos por mes)
  4. 4_shap_global_beeswarm.png        (Criterio 6: Explicabilidad global SHAP del modelo ganador)
  5. 5_shap_local_acierto.png          (Criterio 7: SHAP Waterfall del caso con menor error)
  6. 6_shap_local_error.png            (Criterio 7: SHAP Waterfall del caso con mayor error)
  7. 7_comparacion_experimentos.png    (Síntesis: pronóstico temporal vs generalización entre comunas)

Los casos destacados (aciertos/errores) se eligen a partir de los datos, no a mano, para que
los gráficos sigan siendo correctos si el modelo se reentrena.
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entrenar_modelos_avance3 import (  # noqa: E402
    FEATURES_CAT,
    FEATURES_NUM_A,
    FEATURES_NUM_B,
    MES_FIN_TRAIN,
    MES_INICIO_TRAIN,
    TARGET,
    agregar_features,
    construir_rf,
    nombres_features,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures" / "avance3"

# Configuración visual limpia y legible para diapositivas
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

GRIS_REF = "#555555"
COLOR_GANADOR = "#1f77b4"
COLOR_BASELINE = "#9e9e9e"
# Secuencial: más oscuro = más cerca de diciembre (refuerza la lectura temporal)
COLORES_MES = {10: "#9ecae1", 11: "#4292c6", 12: "#08306b"}
NOMBRE_MES = {10: "Octubre", 11: "Noviembre", 12: "Diciembre"}
MES_CORTO = {10: "Oct", 11: "Nov", 12: "Dic"}

NOMBRES_LEGIBLES = {
    "pct_pobreza": "% Pobreza comunal",
    "lon": "Longitud (Poniente -> Oriente)",
    "poblacion": "Población comunal",
    "lat": "Latitud (Sur -> Norte)",
    "mes_sin": "Estacionalidad (seno del mes)",
    "mes_cos": "Estacionalidad (coseno del mes)",
    "tasa_lag1": "Tasa del mes anterior",
    "tasa_media_previa": "Promedio histórico de la comuna",
    "sector_Poniente": "Sector: Poniente",
    "sector_Centro": "Sector: Centro",
    "sector_Oriente": "Sector: Oriente",
    "sector_Sur": "Sector: Sur",
    "sector_Norte": "Sector: Norte",
    "clasificacion_zona_Urbano": "Zona: Urbano",
    "clasificacion_zona_Urbano_denso": "Zona: Urbano denso",
    "clasificacion_zona_Periurbano": "Zona: Periurbano",
    "clasificacion_zona_Rural": "Zona: Rural",
}

ETIQUETA_Y = "Tasa mensual de hurtos (por 100 mil hab.)"


def _diagonal(ax, lim):
    ax.plot([0, lim], [0, lim], ls="--", lw=1, color=GRIS_REF, zorder=0)
    ax.text(lim * 0.97, lim * 0.97, "ŷ = y", color=GRIS_REF, fontsize=9, ha="right", va="bottom", rotation=45)


def _scatter_por_mes(ax, df, x, y, s=38):
    for mes, color in COLORES_MES.items():
        m = df["mes"] == mes
        ax.scatter(df.loc[m, x], df.loc[m, y], s=s, color=color, alpha=0.8,
                   edgecolors="white", linewidth=0.5, label=NOMBRE_MES[mes], zorder=2)


def _leyenda_meses(ax, **kw):
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=7, label=NOMBRE_MES[m])
               for m, c in COLORES_MES.items()]
    ax.legend(handles=handles, title="Mes (test)", frameon=False, **kw)


def plot_1_eda_recapitulacion(df_comunas: pd.DataFrame):
    """Criterio 2: Asociación negativa entre % Pobreza y Tasa anual de Hurtos (52 comunas)."""
    fig, ax = plt.subplots(figsize=(9, 5.4))

    colores_sector = {
        "Oriente": "#1f77b4",
        "Centro": "#d62728",
        "Poniente": "#ff7f0e",
        "Norte": "#2ca02c",
        "Sur": "#9467bd",
    }
    for sector, grp in df_comunas.groupby("sector"):
        ax.scatter(grp["pct_pobreza"], grp["tasa_hurtos_100k"], label=sector,
                   color=colores_sector.get(sector, "#333333"), s=70, alpha=0.85,
                   edgecolors="white", linewidth=0.8)

    x, y = df_comunas["pct_pobreza"], df_comunas["tasa_hurtos_100k"]
    x_ord = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_ord, np.polyval(np.polyfit(x, y, 1), x_ord), "--", color=GRIS_REF, lw=1.3,
            label="Tendencia lineal")

    r, rho = pearsonr(x, y)[0], spearmanr(x, y)[0]
    polos = ["Santiago", "Providencia", "Estación Central", "Las Condes", "Vitacura"]
    resto = df_comunas[~df_comunas["comuna"].isin(polos)]
    rho_resto = spearmanr(resto["pct_pobreza"], resto["tasa_hurtos_100k"])[0]

    offsets = {"Providencia": (8, -4), "Santiago": (8, 4), "Estación Central": (8, 2),
               "Las Condes": (8, 0), "Vitacura": (8, -10), "La Pintana": (-10, 8), "San Joaquín": (8, 2)}
    for _, row in df_comunas[df_comunas["comuna"].isin(offsets)].iterrows():
        ax.annotate(row["comuna"], (row["pct_pobreza"], row["tasa_hurtos_100k"]),
                    xytext=offsets[row["comuna"]], textcoords="offset points",
                    fontsize=9, color="#222222")

    ax.set_title(
        "Menos pobreza, más hurtos: una asociación negativa moderada\n"
        f"Pearson r = {r:.2f} · Spearman ρ = {rho:.2f} · sin los 5 polos comerciales ρ = {rho_resto:.2f}",
        loc="left", fontsize=12,
    )
    ax.set_xlabel("Pobreza por ingresos comunal (%)")
    ax.set_ylabel("Tasa anual de hurtos (por 100 mil hab.)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(title="Sector RM", frameon=False)
    fig.text(0.01, -0.02, "Nota: la tasa se calcula sobre población residente; en comunas comerciales "
             "los hurtos ocurren sobre población flotante, lo que infla su tasa.", fontsize=8.5, color=GRIS_REF)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "1_eda_pobreza_vs_hurtos.png", bbox_inches="tight")
    plt.close(fig)


def plot_2_real_vs_predicho(df_test: pd.DataFrame, met: pd.DataFrame, info: dict):
    """Criterio 5: Real vs Predicho — Regresión Lineal (46.0%) vs Random Forest (60.4%)."""
    fila = met.set_index("Modelo")
    paneles = [
        ("pred_lineal", "Regresión Lineal Múltiple", "Regresión Lineal Múltiple"),
        ("pred_rf", "Random Forest Regressor", "Random Forest Regressor"),
    ]
    lim = float(np.ceil(df_test[[TARGET] + [p[0] for p in paneles]].max().max() / 50) * 50) + 10

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5), sharex=True, sharey=True)
    for ax, (col, nombre_met, titulo) in zip(axes, paneles):
        _diagonal(ax, lim)
        _scatter_por_mes(ax, df_test, TARGET, col)
        m = fila.loc[nombre_met]
        etiqueta = " (ganador)" if nombre_met == info["ganador"] else ""
        ax.set_title(f"{titulo}{etiqueta}", loc="left")
        ax.text(0.03, 0.97, f"R² = {m.R2_Test:.3f} ({m.R2_Test*100:.1f}%)\nMAE = {m.MAE_Test:.2f}\nRMSE = {m.RMSE_Test:.2f}",
                transform=ax.transAxes, va="top", fontsize=9.5, color="#333333")
        ax.set_aspect("equal")
        ax.set_xlim(-5, lim)
        ax.set_ylim(-5, lim)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.set_xlabel("Valor real")

    # Anotar los 3 mayores errores del modelo ganador en su panel
    col_g = f"pred_{info['clave_ganador']}"
    ax_g = axes[[p[0] for p in paneles].index(col_g)]
    top = df_test.sort_values("error_abs_ganador", ascending=False).drop_duplicates("comuna").head(3).sort_values(col_g, ascending=False)
    for k, (_, r) in enumerate(top.iterrows()):
        ax_g.annotate(f"{r['comuna']} ({MES_CORTO[r['mes']]})", (r[TARGET], r[col_g]),
                      xytext=(lim * 0.08, lim * (0.62 - 0.08 * k)), textcoords="data",
                      ha="left", va="center", fontsize=8.5,
                      arrowprops=dict(arrowstyle="-", color=GRIS_REF, lw=0.6, shrinkB=4))

    axes[0].set_ylabel("Valor predicho (ŷ)")
    _leyenda_meses(axes[1], loc="lower right", fontsize=9)

    fig.suptitle("Random Forest sube la explicación del 45.1% al 60.4% y reduce el error medio en 24%\n",
                 x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.905, f"Real vs. predicho en test (oct–dic 2023, n = {len(df_test)}, mín. 2 comunas por hoja). "
             f"Unidad: {ETIQUETA_Y.lower()}.",
             fontsize=10, color="#333333")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES_DIR / "2_real_vs_predicho.png", bbox_inches="tight")
    plt.close(fig)


def plot_3_residuos(df_test: pd.DataFrame, info: dict):
    """Criterio 5: Residuos e = y - y_hat vs predicho para AMBOS modelos + distribución por mes."""
    df_p = df_test.copy()
    df_p["residuo_lineal"] = (df_p[TARGET] - df_p["pred_lineal"]).round(2)
    df_p["residuo_rf"] = (df_p[TARGET] - df_p["pred_rf"]).round(2)

    fig, (ax0, ax1, ax2) = plt.subplots(
        1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.35, 0.9]}, sharey=True
    )

    paneles_res = [
        (ax0, "pred_lineal", "residuo_lineal", "Regresión Lineal Múltiple"),
        (ax1, "pred_rf", "residuo_rf", "Random Forest Regressor (ganador)"),
    ]

    for ax, col_pred, col_res, titulo in paneles_res:
        ax.axhline(0, color=GRIS_REF, ls="--", lw=1)
        _scatter_por_mes(ax, df_p, col_pred, col_res, s=40)
        x_medio = (df_p[col_pred].min() + df_p[col_pred].max()) / 2
        df_p["err_tmp"] = df_p[col_res].abs()
        for _, r in df_p.sort_values("err_tmp", ascending=False).drop_duplicates("comuna").head(3).iterrows():
            derecha = r[col_pred] < x_medio * 0.65
            ax.annotate(
                f"{r['comuna']} ({MES_CORTO[r['mes']]}): {r[col_res]:+.1f}",
                (r[col_pred], r[col_res]),
                xytext=(8 if derecha else -8, 0),
                textcoords="offset points",
                ha="left" if derecha else "right",
                va="center",
                fontsize=8.2,
            )
        ax.set_xlabel("Valor predicho (ŷ)")
        ax.set_title(titulo, loc="left")
        ax.grid(True, linestyle=":", alpha=0.4)

    ax0.set_ylabel("Residuo e = y − ŷ\n(positivo = el modelo subestima)")
    _leyenda_meses(ax1, loc="lower right", fontsize=9)

    rng = np.random.default_rng(0)
    ax2.axhline(0, color=GRIS_REF, ls="--", lw=1)
    for i, mes in enumerate(COLORES_MES):
        r = df_p.loc[df_p["mes"] == mes, "residuo_ganador"]
        ax2.scatter(i + rng.uniform(-0.18, 0.18, len(r)), r, s=22, color=COLORES_MES[mes], alpha=0.7,
                    edgecolors="white", linewidth=0.4)
        ax2.hlines(r.mean(), i - 0.3, i + 0.3, color="#c0392b", lw=2.2, zorder=3)
        ax2.text(i + 0.32, r.mean(), f"{r.mean():+.1f}", color="#c0392b", va="center", fontsize=9.5,
                 fontweight="bold")
    ax2.set_xticks(range(3), [NOMBRE_MES[m] for m in COLORES_MES])
    ax2.set_title("Residuo RF por mes (media en rojo)", loc="left")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.suptitle("Residuos de ambos modelos: menor dispersión en Random Forest, con subpredicción en polos comerciales y diciembre",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES_DIR / "3_grafico_residuos.png", bbox_inches="tight")
    plt.close(fig)


def _calcular_shap_comunas_no_vistas(df: pd.DataFrame, mejores_b: dict):
    """Calcula valores SHAP out-of-fold (GroupKFold por comuna) en el modelo socio-territorial (Exp B)."""
    cols = FEATURES_NUM_B + FEATURES_CAT
    gkf = GroupKFold(n_splits=5)

    # Ajustar preprocesador sobre el esquema completo (Categorías fijas de la RM)
    mod_ref = construir_rf(FEATURES_NUM_B, **mejores_b).fit(df[cols], df[TARGET])
    nombres = [NOMBRES_LEGIBLES.get(c, c) for c in nombres_features(mod_ref, FEATURES_NUM_B)]

    vals = np.zeros((len(df), len(nombres)))
    base_vals = np.zeros(len(df))
    data_tr = np.zeros((len(df), len(nombres)))
    preds = np.zeros(len(df))

    for tr_idx, te_idx in gkf.split(df[cols], df[TARGET], groups=df["cut"]):
        mod = construir_rf(FEATURES_NUM_B, **mejores_b).fit(df.iloc[tr_idx][cols], df.iloc[tr_idx][TARGET])
        pre, rf = mod.named_steps["pre"], mod.named_steps["mod"]
        X_tr = pre.transform(df.iloc[tr_idx][cols])
        X_te = pre.transform(df.iloc[te_idx][cols])
        explainer = shap.TreeExplainer(rf, data=shap.sample(X_tr, min(100, len(X_tr)), random_state=0))
        sv = explainer(X_te)
        vals[te_idx] = sv.values
        base_vals[te_idx] = sv.base_values
        data_tr[te_idx] = X_te
        preds[te_idx] = rf.predict(X_te)

    # Filtrar meses Oct-Dic para mantener coherencia con los casos de prueba
    mask_te = (df["mes"] > MES_FIN_TRAIN).values
    exp_oof = shap.Explanation(
        values=vals[mask_te],
        base_values=base_vals[mask_te],
        data=data_tr[mask_te],
        feature_names=nombres,
    )
    meta = df.loc[mask_te, ["comuna", "mes", TARGET]].reset_index(drop=True)
    meta["pred"] = preds[mask_te]
    meta["error_abs"] = (meta[TARGET] - meta["pred"]).abs()
    return exp_oof, meta


def _calcular_shap_con_rezagos(df: pd.DataFrame, modelo_rf):
    """Calcula SHAP del modelo con rezagos (Exp A) como gráfico secundario de contraste."""
    train_mask = df["mes"].between(MES_INICIO_TRAIN, MES_FIN_TRAIN)
    test_mask = df["mes"] > MES_FIN_TRAIN
    cols = FEATURES_NUM_A + FEATURES_CAT
    pre, rf = modelo_rf.named_steps["pre"], modelo_rf.named_steps["mod"]
    nombres = [NOMBRES_LEGIBLES.get(c, c) for c in nombres_features(modelo_rf, FEATURES_NUM_A)]

    X_train_tr = pre.transform(df.loc[train_mask, cols])
    fondo = shap.sample(X_train_tr, 100, random_state=0)
    X_test_df = pd.DataFrame(pre.transform(df.loc[test_mask, cols]), columns=nombres)
    explainer = shap.TreeExplainer(rf, data=fondo)
    return explainer(X_test_df)


def _waterfall(shap_values, meta, idx, tipo, archivo):
    r = meta.loc[idx]
    plt.figure(figsize=(9, 5.2))
    shap.plots.waterfall(shap_values[idx], max_display=8, show=False)
    plt.title(
        f"SHAP local — {tipo}: {r['comuna']} ({NOMBRE_MES[r['mes']]} 2023)\n"
        f"Real = {r[TARGET]:.2f} | Predicho f(x) = {r['pred']:.2f} | "
        f"Residuo = {r[TARGET] - r['pred']:+.2f} hurtos/100 mil hab.",
        fontsize=11, fontweight="bold", pad=14, loc="left",
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / archivo, dpi=200, bbox_inches="tight")
    plt.close()


def plot_4_5_6_shap(df: pd.DataFrame, modelo_rf, info: dict):
    """Criterios 6 y 7: SHAP global (beeswarm) y 2 SHAP locales sobre el modelo ganador regularizado."""
    train_mask = df["mes"].between(MES_INICIO_TRAIN, MES_FIN_TRAIN)
    test_mask = df["mes"] > MES_FIN_TRAIN
    cols = FEATURES_NUM_A + FEATURES_CAT
    pre, rf = modelo_rf.named_steps["pre"], modelo_rf.named_steps["mod"]
    nombres = [NOMBRES_LEGIBLES.get(c, c) for c in nombres_features(modelo_rf, FEATURES_NUM_A)]

    X_train_tr = pre.transform(df.loc[train_mask, cols])
    fondo = shap.sample(X_train_tr, 100, random_state=0)
    X_test_df = pd.DataFrame(pre.transform(df.loc[test_mask, cols]), columns=nombres)
    meta = df.loc[test_mask, ["comuna", "mes", TARGET]].reset_index(drop=True)
    meta["pred"] = rf.predict(X_test_df.values)
    meta["error_abs"] = (meta[TARGET] - meta["pred"]).abs()

    explainer = shap.TreeExplainer(rf, data=fondo)
    shap_values = explainer(X_test_df)

    # 4. SHAP Global principal: Modelo socio-territorial regularizado (sin trampa de RUT)
    plt.figure(figsize=(9.5, 5.5))
    shap.plots.beeswarm(shap_values, max_display=10, show=False)
    plt.title("SHAP Global (Random Forest socio-territorial, mín. 2 comunas por hoja):\n"
              "El % de pobreza comunal es el factor #1, seguido de ubicación y población",
              fontsize=12, fontweight="bold", pad=14, loc="left")
    plt.xlabel("Valor SHAP (aporte a la predicción, hurtos por 100 mil hab.)", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "4_shap_global_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()

    (FIGURES_DIR / "4b_shap_con_rezagos.png").unlink(missing_ok=True)
    _waterfall(shap_values, meta, meta["error_abs"].idxmin(), "caso de menor error", "5_shap_local_acierto.png")
    _waterfall(shap_values, meta, meta["error_abs"].idxmax(), "caso de mayor error", "6_shap_local_error.png")


def plot_7_comparacion_experimentos(met_a: pd.DataFrame, met_b: pd.DataFrame):
    """Síntesis: el mismo tipo de modelo rinde muy distinto según la pregunta que se le hace."""
    colores_tipo = {"Baseline": COLOR_BASELINE, "Candidato": COLOR_GANADOR, "Ablación": "#f0a35e"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # A se muestra con MAE (en R² todas las barras quedan ~0.50-0.60 y se aprecian mejor en error absoluto);
    # B con R² porque el valor cercano a cero o negativo comunica directamente la dificultad de predecir comunas no vistas.
    for ax, met, col, titulo, xlabel, fmt in [
        (ax1, met_a, "MAE_Test", "A. Predicción temporal en las 52 comunas\nTest oct–dic 2023 (sin rezagos temporales)",
         "MAE: error medio absoluto (hurtos por 100 mil hab.) — menor es mejor", "{:.2f}"),
        (ax2, met_b, "R2_CV", "B. Generalización a comunas nunca vistas\nGroupKFold 5-fold por comuna (12 meses)",
         "R²  (0 = igual que predecir la media; negativo = peor)", "{:.2f}"),
    ]:
        d = met.iloc[::-1]
        ax.barh(d["Modelo"], d[col], color=[colores_tipo[t] for t in d["Tipo"]])
        span = d[col].abs().max()
        for i, v in enumerate(d[col]):
            ax.text(v + (0.015 if v >= 0 else -0.015) * span, i, fmt.format(v), va="center",
                    ha="left" if v >= 0 else "right", fontsize=9.5)
        ax.axvline(0, color="#333333", lw=0.8)
        ax.set_title(titulo, loc="left", fontsize=11)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(True, axis="x", linestyle=":", alpha=0.4)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    ax1.set_xlim(0, met_a["MAE_Test"].max() * 1.15)
    lo = min(met_b["R2_CV"].min() - 0.15, -0.2)
    ax2.set_xlim(lo, max(0.4, met_b["R2_CV"].max() + 0.15))

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colores_tipo.values()]
    fig.legend(handles, ["Baseline (sin modelo)", "Modelo candidato", "Ablación (sin % pobreza)"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("El perfil socio-territorial modela el comportamiento temporal (R² = 60.4%), "
                 "pero no predice comunas nuevas (R² ≈ 0)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), w_pad=4)
    fig.savefig(FIGURES_DIR / "7_comparacion_experimentos.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # Eliminar figuras de versiones anteriores con casos fijados a mano
    for viejo in ["5_shap_local_acierto_san_joaquin.png", "6_shap_local_error_santiago_dic.png"]:
        (FIGURES_DIR / viejo).unlink(missing_ok=True)

    df_comunas = pd.read_csv(DATA_PROCESSED / "rm_comunas_pobreza_2023.csv")
    df = agregar_features(pd.read_csv(DATA_PROCESSED / "rm_panel_pobreza_hurtos_2023.csv"))
    df_test = pd.read_csv(MODELS_DIR / "predicciones_test.csv")
    met_a = pd.read_csv(MODELS_DIR / "metricas_comparacion.csv")
    met_b = pd.read_csv(MODELS_DIR / "metricas_generalizacion_comunas.csv")
    info = joblib.load(MODELS_DIR / "info_modelo_ganador.joblib")
    modelo_rf = joblib.load(MODELS_DIR / "modelo_random_forest.joblib")

    print("Generando Gráfico 1: Recapitulación EDA...")
    plot_1_eda_recapitulacion(df_comunas)
    print("Generando Gráfico 2: Real vs. Predicho...")
    plot_2_real_vs_predicho(df_test, met_a, info)
    print("Generando Gráfico 3: Residuos...")
    plot_3_residuos(df_test, info)
    print("Generando Gráficos 4, 5 y 6: SHAP Global y Locales...")
    plot_4_5_6_shap(df, modelo_rf, info)
    print("Generando Gráfico 7: Comparación de experimentos...")
    plot_7_comparacion_experimentos(met_a, met_b)

    print("\n¡Listo! Gráficos guardados en figures/avance3/:")
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  - {p.name}")
