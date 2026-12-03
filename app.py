import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Predicción de Severidad Vial - BPA",
    layout="wide"
)

@st.cache_resource
def cargar_artefacto():
    return joblib.load("modelo_rta_streamlit.joblib")

art = cargar_artefacto()
pipeline = art["pipeline"]
feature_cols = art["feature_cols"]
cat_cols = art["cat_cols"]
num_cols = art["num_cols"]
cat_options = art["cat_options"]
num_ranges = art["num_ranges"]
raw_classes = art.get("class_names", ["Slight Injury", "Serious Injury", "Fatal injury"])
model_name = art.get("model_name", "Random Forest")

if isinstance(raw_classes, dict):
    class_labels = [raw_classes[k] for k in sorted(raw_classes.keys())]
else:
    class_labels = list(raw_classes)

st.title("Predicción de Severidad de Accidentes de Tránsito")
st.caption(f"Modelo cargado: **{model_name}** | Entorno académico controlado (Business Predictive Analytics)")

# Panel lateral con las entradas obtenidas de Train
st.sidebar.header("Variables Preliminares del Accidente")
prioritarias = ["light_conditions", "age_band_of_driver", "type_of_collision", "hour"]
otras_num = [c for c in num_cols if c not in prioritarias]
otras_cat = [c for c in cat_cols if c not in prioritarias]

entradas = {}
LABELS_ES = {
    "light_conditions": "Condiciones de luz",
    "age_band_of_driver": "Rango de edad del conductor",
    "type_of_collision": "Tipo de colisión",
    "hour": "Hora del accidente",
    "day_of_week": "Día de la semana",
    "sex_of_driver": "Sexo del conductor",
    "educational_level": "Nivel educativo",
    "vehicle_driver_relation": "Relación conductor-vehículo",
    "driving_experience": "Experiencia de conducción",
    "type_of_vehicle": "Tipo de vehículo",
    "owner_of_vehicle": "Propietario del vehículo",
    "service_year_of_vehicle": "Antigüedad del vehículo",
    "defect_of_vehicle": "Defecto del vehículo",
    "area_accident_occured": "Zona del accidente",
    "lanes_or_medians": "Carriles o separadores",
    "road_allignment": "Alineación de la vía",
    "types_of_junction": "Tipo de intersección",
    "road_surface_type": "Tipo de superficie de vía",
    "road_surface_conditions": "Estado de la superficie",
    "weather_conditions": "Condiciones climáticas",
    "number_of_vehicles_involved": "Vehículos involucrados",
    "number_of_casualties": "Número de heridos/víctimas",
    "vehicle_movement": "Movimiento del vehículo",
    "casualty_class": "Clase de víctima",
    "sex_of_casualty": "Sexo de la víctima",
    "age_band_of_casualty": "Edad de la víctima",
    "casualty_severity": "Severidad de la víctima",
    "work_of_casuality": "Ocupación de la víctima",
    "fitness_of_casuality": "Estado físico de la víctima",
    "pedestrian_movement": "Movimiento del peatón",
    "cause_of_accident": "Causa del accidente",
}

OPTIONS_ES = {
    "Unknown": "Desconocido",
    "Daylight": "Luz de día",
    "Darkness - lights lit": "Oscuridad - luces encendidas",
    "Darkness - no lighting": "Oscuridad - sin iluminación",
    "Darkness - lights unlit": "Oscuridad - luces apagadas",
    "Under 18": "Menor de 18",
    "Over 51": "Mayor de 51",
    "Vehicle with vehicle collision": "Choque entre vehículos",
    "Collision with roadside objects": "Choque contra objetos en vía",
    "Collision with pedestrians": "Atropello a peatón",
    "Rollover": "Volcadura",
    "Collision with animals": "Choque con animales",
    "Fall from vehicles": "Caída desde vehículo",
    "Other": "Otro",
    "Male": "Masculino",
    "Female": "Femenino",
    "Monday": "Lunes", "Tuesday": "Martes", "Wednesday": "Miércoles",
    "Thursday":
    }

def render_input(col, container):
    if col in num_cols:
        min_v, max_v, med_v = num_ranges[col]
        max_v = max_v if max_v > min_v else min_v + 1
        entradas[col] = container.number_input(
            col, min_value=int(min_v), max_value=int(max_v), value=int(med_v), step=1
        )
    elif col in cat_cols:
        opts = cat_options[col]
        default_idx = opts.index("Unknown") if "Unknown" in opts else 0
        entradas[col] = container.selectbox(col, opts, index=default_idx)

st.sidebar.subheader("Factores Clave")
for col in prioritarias:
    if col in feature_cols:
        render_input(col, st.sidebar)

with st.sidebar.expander("Atributos adicionales", expanded=False):
    for col in otras_num + otras_cat:
        render_input(col, st)

col_izq, col_der = st.columns([1, 1])

with col_izq:
    st.subheader("Registro a evaluar")
    df_input = pd.DataFrame([{col: entradas[col] for col in feature_cols}])
    st.dataframe(df_input.T.rename(columns={0: "Valor seleccionado"}), height=380)

with col_der:
    st.subheader("Resultado de la Inferencia")
    if st.button("Predecir Severidad", type="primary", use_container_width=True):
        pred_idx = int(pipeline.predict(df_input)[0])
        probs = pipeline.predict_proba(df_input)[0]
        etiqueta_pred = class_labels[pred_idx] if pred_idx < len(class_labels) else str(pred_idx)

        if pred_idx == 0:
            st.success(f"**Severidad estimada:** {etiqueta_pred}")
        elif pred_idx == 1:
            st.warning(f"**Severidad estimada:** {etiqueta_pred}")
        else:
            st.error(f"**Severidad estimada:** {etiqueta_pred}")

        df_probs = pd.DataFrame({
            "Clase": class_labels[:len(probs)],
            "Probabilidad (%)": [round(float(p) * 100, 2) for p in probs]
        })
        fig = px.bar(
            df_probs, x="Clase", y="Probabilidad (%)",
            text="Probabilidad (%)", range_y=[0, 100],
            title="Probabilidades estimadas por severidad"
        )
        st.plotly_chart(fig, use_container_width=True)

metrics_df = art.get("metrics_summary")
if isinstance(metrics_df, pd.DataFrame):
    with st.expander("Métricas de evaluación del modelo exportado"):
        st.dataframe(metrics_df, use_container_width=True)
