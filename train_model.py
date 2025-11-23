import pandas as pd
from scipy.io import arff
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Cargar el dataset ARFF
# Asegúrate de que el archivo .arff esté en la misma carpeta
data, meta = arff.loadarff('dataset_rendimiento_clasificacion.arff')
df = pd.DataFrame(data)

# Decodificar bytes a strings (necesario porque arff carga texto como b'Texto')
for col in df.select_dtypes([object]):
    df[col] = df[col].str.decode('utf-8')

print("Datos cargados correctamente:")
print(df.head())

# 2. Preprocesamiento
# Guardamos los encoders para usarlos luego en la app (para que 'Alto' signifique lo mismo)
encoders = {}
cat_cols = ['Genero', 'Nivel_Educativo_Padres', 'Apoyo_Parental', 'Clima_Familiar', 
            'Nivel_Socioeconomico', 'Recursos_Educativos', 'Actividades_Extracurriculares', 'Rendimiento_Academico']

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Separar X (variables) e y (objetivo)
X = df.drop('Rendimiento_Academico', axis=1)
y = df['Rendimiento_Academico']

# 3. Entrenar el Modelo (Árbol de Decisión)
# Usamos max_depth=5 para mantener la interpretabilidad mencionada en el informe
clf = DecisionTreeClassifier(random_state=42, max_depth=5, criterion='entropy') 
clf.fit(X, y)

# 4. Guardar el modelo, los encoders y el orden de las columnas
model_data = {
    "model": clf,
    "encoders": encoders,
    "columns": X.columns.tolist()
}

joblib.dump(model_data, 'modelo_arbol.pkl')

print("---------------------------------------------------------")
print("¡Modelo entrenado y guardado exitosamente como 'modelo_arbol.pkl'!")
print("Ahora puedes ejecutar la aplicación con: streamlit run app.py")