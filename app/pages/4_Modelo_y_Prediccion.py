from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Modelo y Predicción | Hurtos RM 2023",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        html, body, [class*="css"] { font-family: "Source Sans Pro", "Segoe UI", sans-serif; }
        h1, h2 { color: #1f4e78 !important; }
        h3 { color: #2c6e9b !important; }
        div[data-testid="stMetric"] {
            background-color: #f4f8fb;
            border: 1px solid #d5e3ef;
            border-radius: 10px;
            padding: 0.8rem 1rem;
        }
        div[data-testid="stMetricLabel"] p { color: #1f4e78; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_num(valor, decimales=1):
    """Formato numérico chileno: punto de miles y coma decimal."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _resolver_ruta(rel_path: str) -> Path:
    base = Path(__file__).resolve().parents[2]
    candidatos = [Path(rel_path), Path("..") / rel_path, base / rel_path]
    for p in candidatos:
        if p.exists():
            return p
    return base / rel_path


@st.cache_resource
def cargar_modelo():
    ruta_mod = _resolver_ruta("models/modelo_random_forest.joblib")
    ruta_info = _resolver_ruta("models/info_modelo_ganador.joblib")
    return joblib.load(ruta_mod), joblib.load(ruta_info)


@st.cache_data
def cargar_datos():
    met = pd.read_csv(_resolver_ruta("models/metricas_comparacion.csv"))
    comunas = pd.read_csv(_resolver_ruta("data/processed/rm_comunas_pobreza_2023.csv"))
    return met, comunas.sort_values("comuna").reset_index(drop=True)


try:
    modelo_rf, info_modelo = cargar_modelo()
    df_metricas, df_comunas = cargar_datos()
except FileNotFoundError as e:
    st.error(f"No se encontraron los archivos del modelo ({e}). Ejecuta `python scripts/entrenar_modelos_avance3.py`.")
    st.stop()

# ─────────────────────────────────────────────────────────────
# ENCABEZADO
# ─────────────────────────────────────────────────────────────
st.title("🤖 Modelo Predictivo y Predicción en Vivo")
st.caption(
    "Modelo final: **Random Forest Regressor** (`max_depth=4`, `min_samples_leaf=18`, mínimo 2 comunas por hoja). "
    "Entrenamiento: ene–sep 2023 ($n = 468$) · Prueba: oct–dic 2023 ($n = 156$, 52 comunas de la RM)."
)

# ─────────────────────────────────────────────────────────────
# A. MÉTRICAS FINALES Y COMPARACIÓN CON SOLUCIONES BASE
# ─────────────────────────────────────────────────────────────
st.header("📊 A. Métricas Finales y Comparación con Referencias Base")
st.markdown(
    "Todos los modelos se evalúan exactamente sobre el mismo conjunto de prueba (**octubre–diciembre 2023, "
    "n = 156**), usando únicamente variables demográficas y territoriales (sin áreas verdes ni rezagos temporales)."
)

modelos_orden = [
    "Referencia: media de entrenamiento",
    "Referencia: regresión simple (% pobreza)",
    "Regresión Lineal Múltiple",
    "Random Forest Regressor",
]
df_comp = df_metricas[df_metricas["Modelo"].isin(modelos_orden)].copy()
df_comp["Modelo"] = pd.Categorical(df_comp["Modelo"], categories=modelos_orden, ordered=True)
df_comp = df_comp.sort_values("Modelo")

_ST_VERSION = tuple(int(x) for x in st.__version__.split(".")[:2])
ANCHO_COMPLETO = {"width": "stretch"} if _ST_VERSION >= (1, 46) else {"use_container_width": True}

tabla_mostrar = pd.DataFrame({
    "Modelo": df_comp["Modelo"].astype(str).replace({"Random Forest Regressor": "Random Forest Regressor (Modelo final)"}),
    "MAE Test (hurtos/100k)": df_comp["MAE_Test"].map(lambda x: fmt_num(x, 2)),
    "RMSE Test (hurtos/100k)": df_comp["RMSE_Test"].map(lambda x: fmt_num(x, 2)),
    "MAPE Test (%)*": df_comp["MAPE_Test"].map(lambda x: fmt_num(x, 1)),
    "R² Test": df_comp["R2_Test"].map(lambda x: fmt_num(x, 3)),
    "R² Train": df_comp["R2_Train"].map(lambda x: fmt_num(x, 3)),
})
st.dataframe(tabla_mostrar, hide_index=True, **ANCHO_COMPLETO)

n_ceros = info_modelo.get("n_test_ceros", 3)
st.caption(
    f"*`MAPE` calculado sobre registros de prueba con tasa real > 0 (excluye {n_ceros} observaciones rurales "
    "con 0 hurtos registrados en oct–dic para evitar división por cero)."
)

row_media = df_comp[df_comp["Modelo"] == "Referencia: media de entrenamiento"].iloc[0]
row_simple = df_comp[df_comp["Modelo"] == "Referencia: regresión simple (% pobreza)"].iloc[0]
row_rf = df_comp[df_comp["Modelo"] == "Random Forest Regressor"].iloc[0]

mejora_media = (1 - row_rf["MAE_Test"] / row_media["MAE_Test"]) * 100
mejora_simple = (1 - row_rf["MAE_Test"] / row_simple["MAE_Test"]) * 100

k1, k2, k3 = st.columns(3)
k1.metric(
    "MAE Modelo Final",
    f"{fmt_num(row_rf['MAE_Test'], 2)} / 100k hab.",
    delta=f"-{fmt_num(mejora_media, 1)}% vs. media constante",
    delta_color="normal",
)
k2.metric(
    "Mejora sobre Regresión 1 Variable",
    f"-{fmt_num(mejora_simple, 1)}% en MAE",
    delta=f"R² sube de {fmt_num(row_simple['R2_Test'], 3)} a {fmt_num(row_rf['R2_Test'], 3)}",
)
k3.metric(
    "Consistencia Train vs. Test",
    f"R² Test = {fmt_num(row_rf['R2_Test']*100, 1)}%",
    delta=f"R² Train = {fmt_num(row_rf['R2_Train']*100, 1)}% (sin sobreajuste)",
    delta_color="off",
)

st.info(
    "**Lectura comparativa:** La media constante no explica variación ($R^2 = -0,011$) y comete un error promedio de "
    f"{fmt_num(row_media['MAE_Test'], 2)} hurtos/100k. Una regresión simple con solo `% pobreza` explica el "
    f"{fmt_num(row_simple['R2_Test']*100, 1)}% ($MAE = {fmt_num(row_simple['MAE_Test'], 2)}$). El **Random Forest final** "
    "incorpora territorio y relaciones no lineales, reduciendo el error a la mitad en términos porcentuales "
    f"(MAPE de {fmt_num(row_media['MAPE_Test'], 1)}% a {fmt_num(row_rf['MAPE_Test'], 1)}%) y alcanzando $R^2 = {fmt_num(row_rf['R2_Test']*100, 1)}\\%$."
)

st.divider()

# ─────────────────────────────────────────────────────────────
# B. DEMOSTRACIÓN DE PREDICCIÓN EN VIVO
# ─────────────────────────────────────────────────────────────
st.header("🎯 B. Demostración de Predicción en Vivo")
st.markdown(
    "Selecciona una comuna para cargar su perfil de referencia o ajusta directamente cualquier parámetro para "
    "ejecutar una predicción real con el modelo entrenado."
)

sectores_disp = sorted(df_comunas["sector"].unique().tolist())
zonas_disp = sorted(df_comunas["clasificacion_zona"].unique().tolist())
lista_comunas = df_comunas["comuna"].tolist()
idx_default = lista_comunas.index("Cerro Navia") if "Cerro Navia" in lista_comunas else 0


def _cargar_perfil_comuna():
    com_sel = st.session_state["comuna_ref"]
    fila = df_comunas[df_comunas["comuna"] == com_sel].iloc[0]
    st.session_state["in_pobreza"] = float(fila["pct_pobreza"])
    st.session_state["in_pob"] = int(fila["poblacion"])
    st.session_state["in_sector"] = str(fila["sector"])
    st.session_state["in_zona"] = str(fila["clasificacion_zona"])
    st.session_state["in_lat"] = float(fila["lat"])
    st.session_state["in_lon"] = float(fila["lon"])


if "comuna_ref" not in st.session_state:
    st.session_state["comuna_ref"] = lista_comunas[idx_default]
    _cargar_perfil_comuna()

st.selectbox(
    "Perfil base de comuna (opcional, para prellenar los controles)",
    options=lista_comunas,
    key="comuna_ref",
    on_change=_cargar_perfil_comuna,
)

c_izq, c_der = st.columns(2)
with c_izq:
    pct_pobreza = st.slider(
        "Índice de pobreza por ingresos (%)",
        min_value=0.0,
        max_value=30.0,
        step=0.1,
        key="in_pobreza",
    )
    poblacion = st.number_input(
        "Población comunal residente (hab.)",
        min_value=1000,
        max_value=1000000,
        step=5000,
        key="in_pob",
    )
    sector = st.selectbox("Sector de la RM", options=sectores_disp, key="in_sector")

with c_der:
    clasificacion_zona = st.selectbox("Clasificación de zona", options=zonas_disp, key="in_zona")
    lat = st.number_input("Latitud (centroide)", min_value=-34.3, max_value=-32.9, step=0.01, format="%.4f", key="in_lat")
    lon = st.number_input("Longitud (centroide)", min_value=-71.7, max_value=-70.2, step=0.01, format="%.4f", key="in_lon")

X_entrada = pd.DataFrame([{
    "pct_pobreza": float(pct_pobreza),
    "poblacion": int(poblacion),
    "lat": float(lat),
    "lon": float(lon),
    "sector": str(sector),
    "clasificacion_zona": str(clasificacion_zona),
}])

pred_tasa = float(modelo_rf.predict(X_entrada)[0])
pred_casos = pred_tasa * poblacion / 100_000.0
prom_rm = info_modelo.get("y_train_mean", 39.29)
diff_prom = pred_tasa - prom_rm

st.subheader("Resultado de la predicción")
r1, r2, r3 = st.columns(3)
r1.metric(
    "Tasa mensual estimada",
    f"{fmt_num(pred_tasa, 2)} hurtos / 100k hab.",
)
r2.metric(
    "Volumen mensual estimado",
    f"~{fmt_num(pred_casos, 0)} hurtos / mes",
    help="Calculado multiplicando la tasa predicha por la población residente ingresada.",
)
r3.metric(
    "Respecto al promedio RM (ene–sep)",
    f"{'+' if diff_prom >= 0 else ''}{fmt_num(diff_prom, 2)} / 100k",
    delta=f"Promedio base RM = {fmt_num(prom_rm, 2)} / 100k",
    delta_color="off",
)

fila_ref = df_comunas[df_comunas["comuna"] == st.session_state["comuna_ref"]].iloc[0]
es_perfil_exacto = (
    abs(pct_pobreza - float(fila_ref["pct_pobreza"])) < 0.05
    and int(poblacion) == int(fila_ref["poblacion"])
    and sector == str(fila_ref["sector"])
    and clasificacion_zona == str(fila_ref["clasificacion_zona"])
)
tasa_mensual_ref = float(fila_ref["tasa_hurtos_100k"]) / 12.0

texto_ref = (
    f" *(Referencia histórica promedio mensual 2023 de **{fila_ref['comuna']}**: "
    f"{fmt_num(tasa_mensual_ref, 1)} hurtos/100k)*."
    if es_perfil_exacto
    else ""
)

st.success(
    f"**Interpretación en contexto:** Con un **{fmt_num(pct_pobreza, 1)}%** de pobreza y ubicación en zona "
    f"**{clasificacion_zona.replace('_', ' ')}** (sector **{sector}**), el modelo estima una tasa estructural de "
    f"**{fmt_num(pred_tasa, 1)} hurtos mensuales por cada 100.000 habitantes** (~{fmt_num(pred_casos, 0)} casos "
    f"mensuales para {fmt_num(poblacion, 0)} residentes).{texto_ref} Esta estimación sirve como línea base de demanda "
    "esperada según el perfil residencial de la comuna."
)

st.warning(
    "**Limitación de uso:** El modelo emplea únicamente variables censales de **población residente** y no mide "
    "**población flotante**, concentración comercial ni estacionalidad de fin de año. En polos comerciales o de "
    "transporte masivo (como Providencia, Santiago Centro o Estación Central) y durante diciembre, la tasa real "
    "supera sistemáticamente el valor estimado."
)
