import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Configuración de la página
st.set_page_config(page_title="Predicción Rendimiento Académico", layout="centered")

# Título y Descripción del Proyecto
st.title("🎓 Sistema de Predicción de Rendimiento Académico")
st.markdown("""
Esta aplicación permite predecir el rendimiento académico de estudiantes basándose en el análisis 
de factores familiares, socioeconómicos y personales.
*Modelo utilizado: Árbol de Decisión (J48)*
""")

# Cargar el modelo entrenado
try:
    model_data = joblib.load('modelo_arbol.pkl')
    model = model_data['model']
    encoders = model_data['encoders']
    feature_names = model_data['columns']
except FileNotFoundError:
    st.error("⚠️ Error: No se encontró 'modelo_arbol.pkl'. Ejecuta primero train_model.py")
    st.stop()

# --- BARRA LATERAL (INPUTS) ---
st.sidebar.header("📝 Datos del Estudiante")
st.sidebar.info("Modifique los valores para realizar una nueva predicción.")

def user_input_features():
    # Las opciones coinciden exactamente con tu dataset .arff
    genero = st.sidebar.selectbox("Género", ["M", "F"])
    edad = st.sidebar.slider("Edad", 15, 25, 17)
    
    padres = st.sidebar.selectbox("Nivel Educativo de Padres", 
                                  ["Ninguno", "Primaria", "Secundaria", "Superior", "Posgrado"])
    
    apoyo = st.sidebar.select_slider("Apoyo Parental", options=["Bajo", "Medio", "Alto"])
    
    clima = st.sidebar.selectbox("Clima Familiar", ["Negativo", "Neutro", "Positivo"])
    
    socio = st.sidebar.select_slider("Nivel Socioeconómico", options=["Bajo", "Medio", "Alto"])
    
    recursos = st.sidebar.selectbox("Recursos Educativos", ["Sin_acceso", "Parcial", "Completo"])
    
    horas = st.sidebar.slider("Horas de Estudio (Semanales)", 0, 20, 10)
    
    extra = st.sidebar.radio("Actividades Extracurriculares", ["No", "Si"])

    # Crear diccionario
    data = {
        'Genero': genero,
        'Edad': edad,
        'Nivel_Educativo_Padres': padres,
        'Apoyo_Parental': apoyo,
        'Clima_Familiar': clima,
        'Nivel_Socioeconomico': socio,
        'Recursos_Educativos': recursos,
        'Horas_Estudio': horas,
        'Actividades_Extracurriculares': extra
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Mostrar lo que ingresó el usuario
st.subheader("1. Datos Ingresados")
st.dataframe(input_df)

# --- BOTÓN DE PREDICCIÓN ---
if st.button("🔍 Analizar y Predecir"):
    # Codificar las entradas usando los mismos encoders del entrenamiento
    input_encoded = input_df.copy()
    
    # Aplicar transformación de texto a número (Label Encoding)
    for col in input_encoded.columns:
        if col in encoders:
            le = encoders[col]
            input_encoded[col] = le.transform(input_encoded[col])

    # Predecir
    prediction_idx = model.predict(input_encoded)[0]
    
    # Decodificar la respuesta (volver a convertir el número a "Bajo", "Medio", "Alto")
    le_target = encoders['Rendimiento_Academico']
    prediction_label = le_target.inverse_transform([prediction_idx])[0]

    # --- MOSTRAR RESULTADOS ---
    st.subheader("2. Resultado del Análisis")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if prediction_label == "Alto":
            st.success(f"## {prediction_label}")
            st.balloons()
        elif prediction_label == "Medio":
            st.warning(f"## {prediction_label}")
        else:
            st.error(f"## {prediction_label}")

    with col2:
        st.write(f"Según el modelo, el estudiante tendrá un rendimiento **{prediction_label}**.")
        if prediction_label == "Bajo":
            st.write("📢 **Recomendación:** Se sugiere fortalecer el apoyo parental y revisar las horas de estudio.")
    
    # --- EXPLICACIÓN (Importancia de variables) ---
    st.markdown("---")
    st.subheader("3. Factores de Influencia")
    st.write("Importancia de cada factor en la decisión del modelo:")
    
    importances = model.feature_importances_
    feature_imp = pd.DataFrame({'Variable': feature_names, 'Importancia': importances})
    feature_imp = feature_imp.sort_values('Importancia', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(feature_imp['Variable'], feature_imp['Importancia'], color='#4CAF50')
    ax.set_xlabel('Nivel de Importancia')
    st.pyplot(fig)