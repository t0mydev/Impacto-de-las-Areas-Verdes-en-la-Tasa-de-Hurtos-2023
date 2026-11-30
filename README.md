# Pobreza, Estructura Socio-Territorial y Hurtos en la RM (2023)

**Asignatura:** EIN092B — Visualización de Datos  
**Avances 2, 3 y Presentación Final — Semestre 2026-II**  
**Profesor:** Jesús A. Parra  
**Equipo:** Vicente Paredes · Tomás Armijo · Francisca Matamala

---

## Evolución de la Pregunta de Investigación

- **Pregunta inicial (Avance 2):** ¿Existe una relación entre la disponibilidad de áreas verdes (m² por habitante) y la tasa de hurtos (por 100.000 habitantes) en las 52 comunas de la Región Metropolitana durante 2023?
- **Pregunta refinada (Avance 3 y Presentación Final):** Tras verificar en el EDA que las áreas verdes no explican los hurtos y excluyen 8 comunas rurales sin catastro MINVU, el estudio se centra en: *¿En qué medida el índice de pobreza por ingresos y la estructura demográfico-territorial permiten predecir la tasa mensual de hurtos en las 52 comunas de la RM durante 2023?*

**Variables (enfoque actual):**  
- **Y (objetivo):** Tasa mensual de hurtos por 100.000 habitantes (`tasa_mensual_100k`)  
- **X (explicativas):** `% Pobreza`, `Población`, `Latitud`, `Longitud`, `Sector` y `Clasificación de zona`  
- **T (contexto):** 52 comunas de la RM × 12 meses, año 2023 ($n = 624$)

---

## Estructura del Repositorio

```
proyecto_viz/
├── app/
│   ├── app.py                              # Página de inicio de la aplicación Streamlit
│   └── pages/
│       ├── 1_Contexto_y_Datos.py           # Fuentes de datos y calidad (Avance 2)
│       ├── 2_EDA.py                        # Análisis exploratorio univariado y bivariado (Avance 2)
│       ├── 3_Analisis_de_la_Pregunta.py    # Correlación, mapa y series de áreas verdes (Avance 2)
│       └── 4_Modelo_y_Prediccion.py        # Métricas finales (MAE, RMSE, MAPE, R²) y predicción en vivo
├── data/
│   ├── raw/                                # Datos originales sin modificar
│   └── processed/                          # Datos procesados listos para análisis
│       ├── rm_comunas_2023.csv             # Consolidado anual con áreas verdes (52 × 15)
│       ├── rm_hurtos_mensuales_2023.csv    # Serie mensual de hurtos (624 filas)
│       ├── rm_comunas_pobreza_2023.csv     # Dataset comunal sin áreas verdes (52 × 10, 0 nulos)
│       └── rm_panel_pobreza_hurtos_2023.csv # Panel mensual pobreza + hurtos (624 × 12, 0 nulos)
├── figures/
│   ├── *.png                               # Figuras exploratorias del Avance 2
│   └── avance3/                            # Figuras de rendimiento, residuos y SHAP (7 PNG)
├── models/                                 # Modelos entrenados (.joblib) y tablas de métricas (.csv)
├── notebooks/
│   ├── estructura_y_calidad_datos.ipynb    # Sección 3.1: Estructura y calidad de datos
│   └── analisis_exploratorio.ipynb         # Secciones 3.2-3.3: EDA completo
├── scripts/
│   ├── build_dataset.py                    # Construcción del dataset base (Avance 2)
│   ├── entrenar_modelos_avance3.py         # Entrenamiento, referencias simples y métricas finales
│   └── generar_graficos_avance3.py         # Generación de figuras y gráficos SHAP
├── requirements.txt                        # Dependencias Python
└── README.md                               # Este archivo
```

---

## Fuentes de Datos

| Dataset | Fuente | Filas | Período |
|---------|--------|-------|---------|
| Catastro Áreas Verdes | IDE MINVU – INE | 18.173 | 2022-2023 |
| Registros delictuales | CEAD – Subsec. Prevención del Delito | 1.987.200 | 2001-2023 |
| Demografía y pobreza | SAE – Min. Desarrollo Social | 346 | 2023 |

---

## Instalación y Uso

### Requisitos
- Python 3.10+
- Las dependencias listadas en `requirements.txt`

### Pasos

```bash
# 1. Clonar el repositorio
git clone <url_repositorio>
cd proyecto_viz

# 2. Crear entorno virtual (recomendado)
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación Streamlit
streamlit run app/app.py
```

La aplicación se abrirá automáticamente en `http://localhost:8501`.

### Ejecutar notebooks

```bash
# Abrir Jupyter desde la raíz del proyecto
jupyter notebook
# Navegar a notebooks/ y abrir en orden:
# 1. estructura_y_calidad_datos.ipynb
# 2. analisis_exploratorio.ipynb
```

---

## Hallazgos Principales

1. **Correlación positiva débil-moderada** (Pearson r = 0,371; p = 0,013) entre m²/hab de áreas verdes y tasa de hurtos.  
2. **Resultado contraintuitivo** explicado por variables confundidoras: comunas de ingresos altos tienen más áreas verdes *y* más hurtos por actividad comercial y población flotante.  
3. **La pobreza es el principal predictor negativo** (r = −0,517): las comunas más pobres presentan menores tasas de hurto, no mayores.  
4. **Alta concentración:** 5 comunas explican el 45,3% de todos los hurtos de la RM (Providencia, Santiago, Estación Central, La Reina, Cerrillos).  
5. **Sin catastro MINVU:** 8 comunas rurales quedan fuera del análisis de áreas verdes (Tiltil, Calera de Tango, Paine, Curacaví, María Pinto, San Pedro, El Monte, Isla de Maipo).

---

## Avance 3 — Pobreza, estructura territorial y hurtos (modelamiento)

En el Avance 3 el foco pasa de las áreas verdes a la **pobreza comunal**, con un panel mensual de 52 comunas × 12 meses (`data/processed/rm_panel_pobreza_hurtos_2023.csv`).

### Ejecución

```bash
python scripts/entrenar_modelos_avance3.py            # entrena y guarda modelos/métricas en models/
python scripts/entrenar_modelos_avance3.py --rebuild  # además regenera los CSV procesados
python scripts/generar_graficos_avance3.py            # genera las 7 figuras en figures/avance3/
```

### Diseño experimental

Para responder la pregunta del proyecto sin desvirtuar el análisis con rezagos temporales (`tasa_lag1`), los modelos se entrenan **únicamente con variables demográficas y territoriales**: `% Pobreza`, `Población`, `Latitud`, `Longitud`, `Sector` y `Clasificación de zona`.

Para evitar el sobreajuste y que el Random Forest memorice comunas individuales aislándolas por su nivel de pobreza ("efecto RUT"), se regulariza con **`min_samples_leaf = 18`** (con 9 meses por comuna en entrenamiento, obliga a agrupar siempre al menos a 2 comunas distintas por hoja).

- **Entrenamiento:** Enero a Septiembre 2023 ($n = 468$, 9 meses × 52 comunas).
- **Prueba:** Octubre a Diciembre 2023 ($n = 156$, 3 meses × 52 comunas).
- **Ablación:** Se reentrena el modelo eliminando `% Pobreza` para cuantificar su aporte neto.

### Hallazgos del Modelamiento y Comparación Final (Test: Oct–Dic 2023, n = 156)

1. **Supera a las referencias base:** Frente a predecir la **media constante de entrenamiento** ($MAE = 23.72$, $MAPE = 66.1\%$, $R^2 = -0.011$) y frente a una **regresión simple con solo `% Pobreza`** ($MAE = 20.66$, $MAPE = 54.7\%$, $R^2 = 0.241$), el **Random Forest final** reduce el MAE a **$14.37$**, el RMSE a **$25.21$**, el MAPE a **$33.4\%$** *(sobre $n = 153$ con tasa $> 0$)* y alcanza **$R^2 = 60.4\%$** ($R^2_{\text{Train}} = 56.7\%$). También supera a la **Regresión Lineal Múltiple** ($R^2 = 45.1\%$, $MAE = 18.96$), reduciendo el MAE en **24.2%**.
2. **La pobreza sí aporta valor explicativo real:** Al quitar el `% Pobreza` (prueba de ablación), el $R^2$ cae de $60.4\%$ a **$50.4\%$** (y el MAE empeora a 15.98). La pobreza explica 10 puntos porcentuales netos.
3. **SHAP Global:** El `% Pobreza` comunal es el factor #1 de importancia (65.9%), seguido por la longitud este-oeste (11.5%) y latitud (6.7%).
4. **Residuos y estacionalidad:** El error medio aumenta hacia fin de año (+2.0 en Octubre $\to$ +3.8 en Noviembre $\to$ +6.4 en Diciembre) por el incremento estacional de la actividad comercial.
5. **El 40% no explicado (Limitación / Trabajo Futuro):** Los mayores errores se concentran en comunas comerciales de alto flujo (Providencia, Estación Central, Santiago Centro). Esto evidencia que las tasas per cápita del censo residencial no capturan la **población flotante**.

### Figuras (`figures/avance3/`)

| Archivo | Contenido |
|---|---|
| `1_eda_pobreza_vs_hurtos.png` | Pobreza vs tasa anual de hurtos (52 comunas) y polos comerciales |
| `2_real_vs_predicho.png` | Real vs predicho: Regresión Lineal (45.1%) vs Random Forest (60.4%), coloreado por mes |
| `3_grafico_residuos.png` | Residuos vs predicho para ambos modelos (Lineal y Random Forest) y error medio mensual |
| `4_shap_global_beeswarm.png` | SHAP global: % Pobreza como factor #1 de impacto en el modelo |
| `5_shap_local_acierto.png` | SHAP local de acierto: Cerro Navia (Octubre 2023, error +0.06) |
| `6_shap_local_error.png` | SHAP local de alto error: Providencia (Octubre 2023, residuo +140.75 por flujo comercial) |
| `7_comparacion_experimentos.png` | Síntesis de modelos vs referencias simples y validación por comuna |

---

## Descripción de las Páginas Streamlit

| Página | Propósito |
|--------|-----------|
| **🏠 Inicio** | Presentación del proyecto, evolución de la pregunta y enlace al modelo final |
| **📋 Contexto y Datos** | Cobertura geográfica, calidad de datos y diccionario de variables (Avance 2) |
| **📊 EDA** | Distribuciones, relaciones bivariadas y análisis multivariado (Avance 2) |
| **🔍 Análisis de la Pregunta** | Correlación, mapa choropleth, serie temporal y regresión (Avance 2) |
| **🤖 Modelo y Predicción** | Métricas finales (`MAE`, `RMSE`, `MAPE`, `R²`) frente a referencias base y predicción en vivo |

---

## Dependencias Principales

```
streamlit>=1.32.0
pandas>=2.0.0
plotly>=5.18.0
scipy>=1.11.0
statsmodels>=0.14.0
scikit-learn>=1.5.0
shap>=0.46.0
joblib>=1.4.0
```

Ver `requirements.txt` para la lista completa con todas las versiones fijadas.
