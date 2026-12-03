import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Predicción de Severidad Vial - BPA",
    layout="wide"
)

# ---------------------------------------------------------------------------
# Traducciones (solo para mostrar). El modelo sigue recibiendo los valores
# originales en inglés, tal como fue entrenado.
# ---------------------------------------------------------------------------
ETIQUETAS_VARIABLES = {
    "day_of_week": "Día de la semana",
    "age_band_of_driver": "Rango de edad del conductor",
    "sex_of_driver": "Sexo del conductor",
    "educational_level": "Nivel educativo del conductor",
    "vehicle_driver_relation": "Relación conductor-vehículo",
    "driving_experience": "Experiencia de manejo",
    "type_of_vehicle": "Tipo de vehículo",
    "owner_of_vehicle": "Propietario del vehículo",
    "area_accident_occurred": "Zona del accidente",
    "lanes_or_medians": "Carriles o medianas",
    "road_alignment": "Alineación de la vía",
    "types_of_junction": "Tipo de intersección",
    "road_surface_type": "Tipo de superficie de la vía",
    "road_surface_conditions": "Condición de la superficie",
    "light_conditions": "Condiciones de iluminación",
    "weather_conditions": "Condiciones climáticas",
    "type_of_collision": "Tipo de colisión",
    "vehicle_movement": "Movimiento del vehículo",
    "pedestrian_movement": "Movimiento del peatón",
    "number_of_vehicles_involved": "N.º de vehículos involucrados",
    "number_of_casualties": "N.º de víctimas",
    "hour": "Hora del accidente (0-23)",
}

TRADUCCION_VALORES = {
    "day_of_week": {
        "Monday": "Lunes", "Tuesday": "Martes", "Wednesday": "Miércoles",
        "Thursday": "Jueves", "Friday": "Viernes", "Saturday": "Sábado",
        "Sunday": "Domingo",
    },
    "age_band_of_driver": {
        "Under 18": "Menos de 18 años", "18-30": "18 a 30 años",
        "31-50": "31 a 50 años", "Over 51": "Más de 51 años",
        "Unknown": "Desconocido",
    },
    "sex_of_driver": {
        "Female": "Femenino", "Male": "Masculino", "Unknown": "Desconocido",
    },
    "educational_level": {
        "Illiterate": "Analfabeto",
        "Writing & reading": "Sabe leer y escribir",
        "Elementary school": "Primaria",
        "Junior high school": "Secundaria básica (primer ciclo)",
        "High school": "Secundaria",
        "Above high school": "Superior (más que secundaria)",
        "Unknown": "Desconocido",
    },
    "vehicle_driver_relation": {
        "Employee": "Empleado", "Owner": "Propietario", "Other": "Otro",
        "Unknown": "Desconocido",
    },
    "driving_experience": {
        "No Licence": "Sin licencia", "Below 1yr": "Menos de 1 año",
        "1-2yr": "1 a 2 años", "2-5yr": "2 a 5 años",
        "5-10yr": "5 a 10 años", "Above 10yr": "Más de 10 años",
        "Unknown": "Desconocido",
    },
    "type_of_vehicle": {
        "Automobile": "Automóvil",
        "Bajaj": "Bajaj (mototaxi)",
        "Bicycle": "Bicicleta",
        "Long lorry": "Camión largo",
        "Lorry (11-40Q)": "Camión (11-40 quintales)",
        "Lorry (41-100Q)": "Camión (41-100 quintales)",
        "Motorcycle": "Motocicleta",
        "Other": "Otro",
        "Pick up upto 10Q": "Camioneta pick-up (hasta 10 quintales)",
        "Public (12 seats)": "Transporte público (12 asientos)",
        "Public (13-45 seats)": "Transporte público (13-45 asientos)",
        "Public (> 45 seats)": "Transporte público (más de 45 asientos)",
        "Ridden horse": "Caballo montado",
        "Special vehicle": "Vehículo especial",
        "Stationwagen": "Station wagon",
        "Taxi": "Taxi",
        "Turbo": "Turbo (camión)",
        "Unknown": "Desconocido",
    },
    "owner_of_vehicle": {
        "Governmental": "Gubernamental", "Organization": "Organización",
        "Owner": "Propietario", "Other": "Otro", "Unknown": "Desconocido",
    },
    "area_accident_occurred": {
        "Church areas": "Zona de iglesias",
        "Hospital areas": "Zona de hospitales",
        "Industrial areas": "Zona industrial",
        "Market areas": "Zona de mercados",
        "Office areas": "Zona de oficinas",
        "Other": "Otro",
        "Outside rural areas": "Fuera de zonas rurales",
        "Recreational areas": "Zona recreativa",
        "Residential areas": "Zona residencial",
        "Rural village areas": "Zona de aldea rural",
        "School areas": "Zona escolar",
        "Unknown": "Desconocido",
    },
    "lanes_or_medians": {
        "Double carriageway (median)": "Calzada doble (con mediana)",
        "One way": "Un solo sentido",
        "Two-way (divided with broken lines road marking)":
            "Doble sentido (dividida con línea discontinua)",
        "Two-way (divided with solid lines road marking)":
            "Doble sentido (dividida con línea continua)",
        "Undivided Two way": "Doble sentido sin división",
        "other": "Otro",
        "Unknown": "Desconocido",
    },
    "road_alignment": {
        "Escarpments": "Escarpes (laderas empinadas)",
        "Gentle horizontal curve": "Curva horizontal suave",
        "Sharp reverse curve": "Curva inversa cerrada",
        "Steep grade downward with mountainous terrain":
            "Pendiente pronunciada descendente, terreno montañoso",
        "Steep grade upward with mountainous terrain":
            "Pendiente pronunciada ascendente, terreno montañoso",
        "Tangent road with flat terrain": "Tramo recto, terreno plano",
        "Tangent road with mild grade and flat terrain":
            "Tramo recto con pendiente leve, terreno plano",
        "Tangent road with mountainous terrain and":
            "Tramo recto, terreno montañoso",
        "Tangent road with rolling terrain": "Tramo recto, terreno ondulado",
        "Unknown": "Desconocido",
    },
    "types_of_junction": {
        "No junction": "Sin intersección",
        "Crossing": "Cruce",
        "O Shape": "Intersección en O (rotonda)",
        "T Shape": "Intersección en T",
        "X Shape": "Intersección en X",
        "Y Shape": "Intersección en Y",
        "Other": "Otro",
        "Unknown": "Desconocido",
    },
    "road_surface_type": {
        "Asphalt roads": "Asfalto",
        "Asphalt roads with some distress": "Asfalto con deterioro",
        "Earth roads": "Tierra",
        "Gravel roads": "Grava / afirmado",
        "Other": "Otro",
        "Unknown": "Desconocido",
    },
    "road_surface_conditions": {
        "Dry": "Seca",
        "Wet or damp": "Mojada o húmeda",
        "Flood over 3cm. deep": "Inundada (más de 3 cm)",
        "Snow": "Nieve",
    },
    "light_conditions": {
        "Daylight": "Luz de día",
        "Darkness - lights lit": "Oscuridad - alumbrado encendido",
        "Darkness - lights unlit": "Oscuridad - alumbrado apagado",
        "Darkness - no lighting": "Oscuridad - sin alumbrado",
    },
    "weather_conditions": {
        "Normal": "Normal",
        "Cloudy": "Nublado",
        "Fog or mist": "Niebla o neblina",
        "Raining": "Lluvia",
        "Raining and Windy": "Lluvia y viento",
        "Windy": "Ventoso",
        "Snow": "Nieve",
        "Other": "Otro",
        "Unknown": "Desconocido",
    },
    "type_of_collision": {
        "Vehicle with vehicle collision": "Choque entre vehículos",
        "Collision with pedestrians": "Atropello a peatones",
        "Collision with animals": "Choque con animales",
        "Collision with roadside objects": "Choque con objetos al costado de la vía",
        "Collision with roadside-parked vehicles":
            "Choque con vehículos estacionados al costado",
        "Fall from vehicles": "Caída desde el vehículo",
        "Rollover": "Volcadura",
        "With Train": "Colisión con tren",
        "Other": "Otro",
        "Unknown": "Desconocido",
    },
    "vehicle_movement": {
        "Going straight": "Avanzando recto",
        "Entering a junction": "Entrando a una intersección",
        "Overtaking": "Adelantando",
        "Turnover": "Volcándose",
        "U-Turn": "Giro en U",
        "Moving Backward": "Retrocediendo",
        "Reversing": "En reversa",
        "Stopping": "Deteniéndose",
        "Waiting to go": "Esperando para avanzar",
        "Parked": "Estacionado",
        "Getting off": "Bajando del vehículo",
        "Other": "Otro",
        "Unknown": "Desconocido",
    },
    "pedestrian_movement": {
        "Not a Pedestrian": "No es un peatón",
        "Crossing from driver's nearside":
            "Cruzando por el lado cercano al conductor",
        "Crossing from nearside - masked by parked or stationary vehicle":
            "Cruzando por el lado cercano, oculto por vehículo estacionado o detenido",
        "Crossing from offside - masked by  parked or stationary vehicle":
            "Cruzando por el lado lejano, oculto por vehículo estacionado o detenido",
        "In carriageway, stationary - not crossing  (standing or playing)":
            "En la calzada, detenido sin cruzar (parado o jugando)",
        "In carriageway, stationary - not crossing  (standing or playing) - masked by parked or stationary vehicle":
            "En la calzada, detenido sin cruzar, oculto por vehículo estacionado o detenido",
        "Walking along in carriageway, back to traffic":
            "Caminando por la calzada, de espaldas al tráfico",
        "Walking along in carriageway, facing traffic":
            "Caminando por la calzada, de frente al tráfico",
        "Unknown or other": "Desconocido u otro",
    },
}

TRADUCCION_CLASES = {
    "Slight Injury": "Lesión leve",
    "Serious Injury": "Lesión grave",
    "Fatal injury": "Lesión fatal",
}


def etiqueta_var(col):
    return ETIQUETAS_VARIABLES.get(col, col)


def etiqueta_valor(col, valor):
    return TRADUCCION_VALORES.get(col, {}).get(valor, valor)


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
class_labels_es = [TRADUCCION_CLASES.get(c, c) for c in class_labels]

st.title("Predicción de Severidad de Accidentes de Tránsito")
st.caption(f"Modelo cargado: **{model_name}** | Entorno académico controlado (Business Predictive Analytics)")

# Panel lateral con las entradas obtenidas de Train
st.sidebar.header("Variables Preliminares del Accidente")
prioritarias = ["light_conditions", "age_band_of_driver", "type_of_collision", "hour"]
otras_num = [c for c in num_cols if c not in prioritarias]
otras_cat = [c for c in cat_cols if c not in prioritarias]

entradas = {}

def render_input(col, container):
    if col in num_cols:
        min_v, max_v, med_v = num_ranges[col]
        max_v = max_v if max_v > min_v else min_v + 1
        entradas[col] = container.number_input(
            etiqueta_var(col), min_value=int(min_v), max_value=int(max_v),
            value=int(med_v), step=1, key=f"in_{col}"
        )
    elif col in cat_cols:
        opts = list(cat_options[col])
        # Los días se muestran en orden lunes -> domingo
        if col == "day_of_week":
            orden = list(TRADUCCION_VALORES["day_of_week"].keys())
            opts = [o for o in orden if o in opts] + [o for o in opts if o not in orden]
        default_idx = opts.index("Unknown") if "Unknown" in opts else 0
        entradas[col] = container.selectbox(
            etiqueta_var(col), opts, index=default_idx,
            format_func=lambda v, c=col: etiqueta_valor(c, v),
            key=f"in_{col}"
        )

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
    # El modelo recibe los valores originales (en inglés)
    df_input = pd.DataFrame([{col: entradas[col] for col in feature_cols}])
    # La tabla mostrada al usuario va en español
    df_mostrar = pd.DataFrame({
        "Variable": [etiqueta_var(c) for c in feature_cols],
        "Valor seleccionado": [
            etiqueta_valor(c, entradas[c]) if c in cat_cols else str(entradas[c])
            for c in feature_cols
        ],
    }).set_index("Variable")
    st.dataframe(df_mostrar, height=380)

with col_der:
    st.subheader("Resultado de la Inferencia")
    if st.button("Predecir Severidad", type="primary", use_container_width=True):
        pred_idx = int(pipeline.predict(df_input)[0])
        probs = pipeline.predict_proba(df_input)[0]
        etiqueta_pred = class_labels_es[pred_idx] if pred_idx < len(class_labels_es) else str(pred_idx)

        if pred_idx == 0:
            st.success(f"**Severidad estimada:** {etiqueta_pred}")
        elif pred_idx == 1:
            st.warning(f"**Severidad estimada:** {etiqueta_pred}")
        else:
            st.error(f"**Severidad estimada:** {etiqueta_pred}")

        df_probs = pd.DataFrame({
            "Clase": class_labels_es[:len(probs)],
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
