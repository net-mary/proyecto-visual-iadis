import cv2
import os
import tensorflow as tf
import numpy as np
from collections import Counter

# Define las rutas a los modelos
ruta_modelo_rostro = '../models/haarcascade_frontalface_default.xml'
# Crea una lista con los nombres de tus modelos .h5
archivos_modelo_emociones = [
    'fer2013_mini_XCEPTION.99-0.65.hdf5', 
    'emotion_model.hdf5',  # Reemplaza con el nombre de tu archivo
    'FER_model.h5'    # Reemplaza con el nombre de tu archivo
]
ruta_video = '../data/mi_video.mp4'

# Carga los clasificadores
clasificador_rostros = cv2.CascadeClassifier(ruta_modelo_rostro)

# Carga todos los modelos de emociones en una lista
modelos_emociones = []
for archivo in archivos_modelo_emociones:
    ruta_completa = os.path.join('../models', archivo)
    if os.path.exists(ruta_completa):
        modelo = tf.keras.models.load_model(ruta_completa, compile=False)
        modelos_emociones.append(modelo)
        print(f"Modelo {archivo} cargado exitosamente.")
    else:
        print(f"Error: El archivo de modelo {archivo} no se encontró.")

if not modelos_emociones:
    print("No se pudieron cargar modelos de emociones. El script terminará.")
    exit()

# Define las etiquetas de emociones
etiquetas_emociones = ['Enojado', 'Disgusto', 'Miedo', 'Feliz', 'Triste', 'Sorpresa', 'Neutral']

# Carga el video
video = cv2.VideoCapture(ruta_video)
if not video.isOpened():
    print("Error: No se pudo abrir el video.")
    exit()

# Lista para guardar todas las emociones predichas
emociones_detectadas = []

print("Analizando el video...")

frame_count = 0
while True:
    success, frame = video.read()
    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    rostros = clasificador_rostros.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(30, 30)
    )

    if len(rostros) > 0:
        for (x, y, w, h) in rostros:
            rostro_detectado = gray[y:y+h, x:x+w]
            rostro_redimensionado = cv2.resize(rostro_detectado, (64, 64))
            rostro_normalizado = rostro_redimensionado / 255.0
            rostro_modelo = np.expand_dims(rostro_normalizado, axis=0)
            rostro_modelo = np.expand_dims(rostro_modelo, axis=-1)

            predicciones_individuales = []
            for modelo_emociones in modelos_emociones:
                prediccion = modelo_emociones.predict(rostro_modelo)[0]
                indice_emocion = np.argmax(prediccion)
                emocion_predicha = etiquetas_emociones[indice_emocion]
                predicciones_individuales.append(emocion_predicha)
            
            # Decisión por mayoría
            conteo = Counter(predicciones_individuales)
            emocion_final = conteo.most_common(1)[0][0]
            
            emociones_detectadas.append(emocion_final)
    
    frame_count += 1

video.release()
print("\n¡Análisis de video completado! Generando informe...")

# Cuenta la frecuencia de cada emoción
conteo_emociones = Counter(emociones_detectadas)
total_fotogramas_analizados = len(emociones_detectadas)

print("\n--- Informe de Emociones Dominantes ---")
for emocion, count in conteo_emociones.most_common():
    porcentaje = (count / total_fotogramas_analizados) * 100
    print(f"{emocion}: {count} fotogramas ({porcentaje:.2f}%)")

print("---------------------------------------")