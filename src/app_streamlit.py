import streamlit as st
import cv2
import os
import tensorflow as tf
import numpy as np
from collections import Counter, defaultdict
import requests
import json
from datetime import datetime
import tempfile
import plotly.express as px
import pandas as pd
from scipy import ndimage
from sklearn.preprocessing import StandardScaler
import mediapipe as mp
import glob
from pathlib import Path

# Configuración de la página
st.set_page_config(
    page_title="🧠 Análisis Multi-Modelo de Emociones",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

class MultiModelEmotionDetector:
    def __init__(self):
        self.modelos_disponibles = {}
        self.clasificadores_rostro = {}
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_detection = None
        self.face_mesh = None
        self.scaler = StandardScaler()
        
        # Configuraciones para diferentes tipos de clasificadores
        self.config_cascade = {
            'frontal': {'scaleFactor': 1.1, 'minNeighbors': 5, 'minSize': (40, 40), 'maxSize': (300, 300)},
            'profile': {'scaleFactor': 1.1, 'minNeighbors': 4, 'minSize': (30, 30), 'maxSize': (250, 250)},
            'anime': {'scaleFactor': 1.05, 'minNeighbors': 3, 'minSize': (20, 20), 'maxSize': (200, 200)}
        }
        
        self.confianza_minima = 0.6
        
    def escanear_modelos_disponibles(self):
        """Escanea la carpeta models para encontrar todos los modelos disponibles"""
        models_dir = '../models/'
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
            st.warning(f"Carpeta {models_dir} creada. Por favor, añade tus modelos allí.")
            return
        
        # Buscar clasificadores Haar Cascade
        cascade_files = glob.glob(os.path.join(models_dir, '*.xml'))
        for cascade_file in cascade_files:
            nombre = Path(cascade_file).stem
            self.clasificadores_rostro[nombre] = cascade_file
        
        # Buscar modelos de Deep Learning
        model_extensions = ['*.h5', '*.hdf5', '*.pb', '*.tflite', '*.onnx']
        for ext in model_extensions:
            model_files = glob.glob(os.path.join(models_dir, ext))
            for model_file in model_files:
                nombre = Path(model_file).stem
                extension = Path(model_file).suffix
                
                try:
                    if extension in ['.h5', '.hdf5']:
                        modelo = tf.keras.models.load_model(model_file, compile=False)
                        self.modelos_disponibles[nombre] = {
                            'path': model_file,
                            'modelo': modelo,
                            'tipo': 'keras',
                            'input_shape': modelo.input_shape if hasattr(modelo, 'input_shape') else None
                        }
                    elif extension == '.tflite':
                        # Para modelos TensorFlow Lite
                        self.modelos_disponibles[nombre] = {
                            'path': model_file,
                            'modelo': None,  # Se carga cuando se usa
                            'tipo': 'tflite',
                            'input_shape': None  # Se determina al cargar
                        }
                except Exception as e:
                    st.warning(f"No se pudo cargar el modelo {nombre}: {e}")
        
        return len(self.modelos_disponibles) + len(self.clasificadores_rostro)

    def cargar_modelo_tflite(self, model_path):
        """Carga un modelo TensorFlow Lite"""
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return interpreter

    def predecir_con_tflite(self, interpreter, input_data):
        """Hace predicción con modelo TensorFlow Lite"""
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        return interpreter.get_tensor(output_details[0]['index'])

    def detectar_rostros_multi_cascade(self, frame, cascades_seleccionados):
        """Usa múltiples clasificadores Haar Cascade para detectar rostros"""
        rostros_detectados = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        for cascade_name in cascades_seleccionados:
            if cascade_name in self.clasificadores_rostro:
                clasificador = cv2.CascadeClassifier(self.clasificadores_rostro[cascade_name])
                
                # Determinar configuración según el tipo de cascade
                config_key = 'frontal'  # default
                if 'profile' in cascade_name.lower():
                    config_key = 'profile'
                elif 'anime' in cascade_name.lower():
                    config_key = 'anime'
                
                config = self.config_cascade.get(config_key, self.config_cascade['frontal'])
                
                rostros = clasificador.detectMultiScale(gray, **config)
                
                for (x, y, w, h) in rostros:
                    rostros_detectados.append((x, y, w, h, cascade_name))
        
        # Eliminar duplicados
        rostros_filtrados = self.filtrar_rostros_duplicados(rostros_detectados)
        
        return rostros_filtrados, gray

    def filtrar_rostros_duplicados(self, rostros_con_fuente, threshold=0.3):
        """Elimina rostros duplicados de múltiples detectores"""
        rostros_finales = []
        
        for i, (x1, y1, w1, h1, fuente1) in enumerate(rostros_con_fuente):
            es_duplicado = False
            
            for j, (x2, y2, w2, h2, fuente2) in enumerate(rostros_finales):
                iou = self.calcular_iou_simple(x1, y1, w1, h1, x2, y2, w2, h2)
                if iou > threshold:
                    es_duplicado = True
                    break
            
            if not es_duplicado:
                rostros_finales.append((x1, y1, w1, h1, fuente1))
        
        return rostros_finales

    def calcular_iou_simple(self, x1, y1, w1, h1, x2, y2, w2, h2):
        """Calcula IoU entre dos rectángulos"""
        xi1, yi1 = max(x1, x2), max(y1, y2)
        xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0
        
        inter_area = (xi2 - xi1) * (yi2 - yi1)
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0

    def predecir_con_multiples_modelos(self, rostro_gray, modelos_seleccionados):
        """Hace predicciones con múltiples modelos y combina resultados"""
        predicciones_combinadas = []
        metadatos = {}
        
        etiquetas_emociones = ['Enojado', 'Disgusto', 'Miedo', 'Feliz', 'Triste', 'Sorpresa', 'Neutral']
        
        for nombre_modelo in modelos_seleccionados:
            if nombre_modelo not in self.modelos_disponibles:
                continue
                
            modelo_info = self.modelos_disponibles[nombre_modelo]
            
            try:
                if modelo_info['tipo'] == 'keras':
                    prediccion = self.predecir_keras(modelo_info['modelo'], rostro_gray)
                elif modelo_info['tipo'] == 'tflite':
                    prediccion = self.predecir_tflite_modelo(modelo_info['path'], rostro_gray)
                
                if prediccion is not None:
                    predicciones_combinadas.append(prediccion)
                    metadatos[nombre_modelo] = {
                        'confianza_maxima': np.max(prediccion),
                        'emocion_predicha': etiquetas_emociones[np.argmax(prediccion)]
                    }
                    
            except Exception as e:
                st.warning(f"Error con modelo {nombre_modelo}: {e}")
                continue
        
        if predicciones_combinadas:
            # Combinar predicciones (promedio ponderado o votación)
            prediccion_final = np.mean(predicciones_combinadas, axis=0)
            return prediccion_final, metadatos
        
        return None, {}

    def predecir_keras(self, modelo, rostro_gray):
        """Predicción con modelo Keras"""
        # Determinar el tamaño de entrada del modelo
        input_shape = modelo.input_shape
        if len(input_shape) == 4:  # (batch, height, width, channels)
            target_size = (input_shape[2], input_shape[1])  # (width, height)
        else:
            target_size = (64, 64)  # default
        
        # Preprocesar imagen
        rostro_redimensionado = cv2.resize(rostro_gray, target_size)
        rostro_normalizado = rostro_redimensionado / 255.0
        
        # Ajustar dimensiones según el modelo
        if len(input_shape) == 4 and input_shape[-1] == 1:  # Escala de grises
            rostro_modelo = np.expand_dims(rostro_normalizado, axis=0)
            rostro_modelo = np.expand_dims(rostro_modelo, axis=-1)
        elif len(input_shape) == 4 and input_shape[-1] == 3:  # RGB
            rostro_rgb = cv2.cvtColor(rostro_redimensionado, cv2.COLOR_GRAY2RGB)
            rostro_modelo = np.expand_dims(rostro_rgb / 255.0, axis=0)
        else:
            rostro_modelo = rostro_normalizado.flatten().reshape(1, -1)
        
        return modelo.predict(rostro_modelo, verbose=0)[0]

    def predecir_tflite_modelo(self, model_path, rostro_gray):
        """Predicción con modelo TensorFlow Lite"""
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        input_shape = input_details[0]['shape']
        
        if len(input_shape) == 4:
            target_size = (input_shape[2], input_shape[1])
        else:
            target_size = (64, 64)
        
        rostro_redimensionado = cv2.resize(rostro_gray, target_size)
        rostro_normalizado = rostro_redimensionado / 255.0
        
        if len(input_shape) == 4 and input_shape[-1] == 1:
            input_data = np.expand_dims(rostro_normalizado, axis=0)
            input_data = np.expand_dims(input_data, axis=-1).astype(np.float32)
        else:
            input_data = rostro_normalizado.flatten().reshape(1, -1).astype(np.float32)
        
        return self.predecir_con_tflite(interpreter, input_data)[0]

    def analizar_video_multi_modelo(self, video_path, cascades_seleccionados, modelos_seleccionados):
        """Análisis con múltiples modelos y clasificadores"""
        emociones_detectadas = []
        metadatos_frames = []
        estadisticas = {
            'rostros_detectados': 0,
            'frames_procesados': 0,
            'frames_sin_rostro': 0,
            'modelos_usados': modelos_seleccionados,
            'cascades_usados': cascades_seleccionados
        }
        
        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            return None, None, "Error: No se pudo abrir el video."
        
        fps = int(video.get(cv2.CAP_PROP_FPS))
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_skip = max(1, fps // 5)
        
        progress_bar = st.progress(0)
        frame_count = 0
        
        while True:
            success, frame = video.read()
            if not success:
                break
            
            estadisticas['frames_procesados'] += 1
            
            if frame_count % frame_skip != 0:
                frame_count += 1
                continue
            
            # Detectar rostros con múltiples cascades
            rostros_detectados, gray = self.detectar_rostros_multi_cascade(frame, cascades_seleccionados)
            
            if len(rostros_detectados) > 0:
                estadisticas['rostros_detectados'] += len(rostros_detectados)
                
                # Usar el rostro más grande
                rostro_principal = max(rostros_detectados, key=lambda x: x[2] * x[3])
                x, y, w, h, fuente = rostro_principal
                
                rostro_region = gray[y:y+h, x:x+w]
                
                # Predicción con múltiples modelos
                prediccion_final, metadatos_pred = self.predecir_con_multiples_modelos(
                    rostro_region, modelos_seleccionados
                )
                
                if prediccion_final is not None:
                    etiquetas_emociones = ['Enojado', 'Disgusto', 'Miedo', 'Feliz', 'Triste', 'Sorpresa', 'Neutral']
                    indice_emocion = np.argmax(prediccion_final)
                    confianza_maxima = np.max(prediccion_final)
                    
                    if confianza_maxima > self.confianza_minima:
                        emocion_predicha = etiquetas_emociones[indice_emocion]
                        emociones_detectadas.append(emocion_predicha)
                        metadatos_frames.append({
                            'frame': frame_count,
                            'emocion': emocion_predicha,
                            'confianza': confianza_maxima,
                            'detector': fuente,
                            'predicciones_individuales': metadatos_pred
                        })
            else:
                estadisticas['frames_sin_rostro'] += 1
            
            frame_count += 1
            progress_bar.progress(min(frame_count / total_frames, 1.0))
        
        video.release()
        
        if emociones_detectadas:
            return emociones_detectadas, {
                'metadatos_frames': metadatos_frames,
                'estadisticas': estadisticas,
                'confianza_promedio': np.mean([m['confianza'] for m in metadatos_frames])
            }, "Análisis multi-modelo completado exitosamente"
        
        return None, None, "No se detectaron emociones en el video."

# Funciones auxiliares (sin cambios)
def generar_prompt(emocion_dominante, respuesta_padre):
    prompts = {
        "Feliz": f"Un niño autista siente alegría. El padre/cuidador dice que el contexto fue '{respuesta_padre}'. Dame 3 recomendaciones específicas para niños con autismo para fomentar esta emoción positiva y crear rutinas que la refuercen.",
        "Triste": f"Un niño autista siente tristeza. El padre/cuidador dice que la causa fue '{respuesta_padre}'. Dame 3 recomendaciones con ayudas visuales y sensoriales específicas para niños con autismo para ayudarlo a manejar la frustración y tristeza.",
        "Enojado": f"Un niño autista siente enojo. El padre/cuidador dice que la causa fue '{respuesta_padre}'. Dame 3 estrategias específicas para autismo para ayudarlo a autorregularse y expresar su enojo de forma saludable, considerando sensibilidades sensoriales.",
        "Miedo": f"Un niño autista siente miedo. El padre/cuidador dice que el contexto fue '{respuesta_padre}'. Dame 3 técnicas específicas para niños con autismo para manejar la ansiedad y crear sensación de seguridad.",
        "Neutral": f"Un niño autista muestra expresión neutral. El padre/cuidador dice que el contexto fue '{respuesta_padre}'. Dame 3 actividades para estimular la expresión emocional y la comunicación en niños con autismo."
    }
    return prompts.get(emocion_dominante, f"Un niño autista siente {emocion_dominante}. El padre dice que el contexto fue '{respuesta_padre}'. Dame 3 recomendaciones específicas para autismo.")

def obtener_guia_de_ia(prompt):
    API_KEY = "AIzaSyDyocn9NNhObUoOsNJYOrBCo_ouwydNQMA"
    API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
    
    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 300}
    }
    
    url_with_key = f"{API_URL}?key={API_KEY}"
    
    for intento in range(3):
        try:
            response = requests.post(url_with_key, headers=headers, json=body)
            if response.status_code == 200:
                response_data = response.json()
                return response_data['candidates'][0]['content']['parts'][0]['text']
            elif response.status_code == 503:
                st.warning(f"Servidor ocupado, reintentando... (intento {intento + 1}/3)")
                continue
        except Exception as e:
            if intento < 2:
                continue
            return f"Error obteniendo guía de IA: {e}"
    
    return "No se pudo obtener respuesta de la IA después de 3 intentos."

def guardar_interaccion(nombre_usuario, emocion, respuesta, guia_generada):
    log_dir = '../data/'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file_path = os.path.join(log_dir, f'registro_{nombre_usuario}.txt')
    with open(log_file_path, 'a', encoding='utf-8') as f:
        f.write("-------------------------------------\n")
        f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Emoción dominante: {emocion}\n")
        f.write(f"Contexto del cuidador: {respuesta}\n")
        f.write(f"Guía generada por IA:\n{guia_generada}\n")
        f.write("-------------------------------------\n\n")
    
    return log_file_path

# --- INTERFAZ PRINCIPAL ---
def main():
    st.title("🧠 Sistema Multi-Modelo de Análisis Emocional")
    st.markdown("### 🎯 Soporte para múltiples modelos y clasificadores")
    
    # Inicializar detector
    detector = MultiModelEmotionDetector()
    
    # Escanear modelos disponibles
    with st.spinner("🔍 Escaneando modelos disponibles..."):
        num_modelos = detector.escanear_modelos_disponibles()
    
    if num_modelos == 0:
        st.error("❌ No se encontraron modelos en la carpeta '../models/'. Por favor, añade tus modelos.")
        st.info("📁 Formatos soportados: .xml (Haar Cascade), .h5/.hdf5 (Keras), .tflite (TensorFlow Lite)")
        return
    
    st.success(f"✅ Se encontraron {num_modelos} modelos disponibles")
    
    # Sidebar para configuración
    st.sidebar.header("⚙️ Configuración")
    nombre_usuario = st.sidebar.text_input("👤 Nombre del cuidador/terapeuta:", value="")
    
    # Selección de modelos
    st.sidebar.header("🤖 Selección de Modelos")
    
    # Clasificadores de rostros disponibles
    if detector.clasificadores_rostro:
        st.sidebar.subheader("👤 Clasificadores de Rostros")
        cascades_seleccionados = st.sidebar.multiselect(
            "Selecciona clasificadores Haar Cascade:",
            list(detector.clasificadores_rostro.keys()),
            default=list(detector.clasificadores_rostro.keys())[:2] if detector.clasificadores_rostro else []
        )
    else:
        cascades_seleccionados = []
        st.sidebar.warning("No se encontraron clasificadores Haar Cascade (.xml)")
    
    # Modelos de emociones disponibles
    if detector.modelos_disponibles:
        st.sidebar.subheader("😊 Modelos de Emociones")
        modelos_seleccionados = st.sidebar.multiselect(
            "Selecciona modelos de emociones:",
            list(detector.modelos_disponibles.keys()),
            default=list(detector.modelos_disponibles.keys())[:2] if detector.modelos_disponibles else []
        )
        
        # Mostrar información de los modelos
        for nombre, info in detector.modelos_disponibles.items():
            if nombre in modelos_seleccionados:
                st.sidebar.info(f"📊 {nombre}: {info['tipo'].upper()}")
    else:
        modelos_seleccionados = []
        st.sidebar.warning("No se encontraron modelos de emociones")
    
    # Información del niño
    st.sidebar.header("👶 Información del niño")
    edad_nino = st.sidebar.number_input("Edad:", min_value=2, max_value=18, value=6)
    nivel_autismo = st.sidebar.selectbox("Nivel de apoyo:", 
                                        ["Nivel 1 (Apoyo)", "Nivel 2 (Apoyo sustancial)", "Nivel 3 (Apoyo muy sustancial)"])
    
    # Información sobre modelos
    with st.expander("📚 ¿Qué modelos puedes agregar?"):
        st.markdown("""
        ### 🔧 **Tipos de modelos soportados:**
        
        **Clasificadores Haar Cascade (.xml):**
        - `haarcascade_frontalface_default.xml` - Rostros frontales
        - `haarcascade_profileface.xml` - Rostros de perfil
        - `haarcascade_anime.xml` - Rostros de anime/cartoon
        - Cualquier cascade personalizado
        
        **Modelos de Deep Learning:**
        - **Keras (.h5, .hdf5)** - Modelos de TensorFlow/Keras
        - **TensorFlow Lite (.tflite)** - Modelos optimizados
        - Modelos entrenados con FER2013, AffectNet, etc.
        
        ### 📥 **Modelos recomendados para descargar:**
        - FER2013 variants (mini_XCEPTION, ResNet, VGG)
        - AffectNet pre-trained models
        - Custom autism-specific models
        """)
    
    # Sección principal
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📹 Subir Video")
        uploaded_file = st.file_uploader(
            "Selecciona un video del niño", 
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Formatos soportados: MP4, AVI, MOV, MKV"
        )
        
        contexto_situacion = st.text_area(
            "🗣️ Describe el contexto de la situación:",
            placeholder="Ej: Estaba jugando con bloques y se le cayó la torre que había construido...",
            height=100
        )
    
    with col2:
        st.header("🎯 Análisis Multi-Modelo")
        
        if uploaded_file is not None and contexto_situacion and nombre_usuario:
            if not cascades_seleccionados and not modelos_seleccionados:
                st.error("❌ Selecciona al menos un clasificador de rostros y un modelo de emociones")
                return
            
            # Guardar video temporalmente
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                video_path = tmp_file.name
            
            # Análisis multi-modelo
            with st.spinner("🔄 Realizando análisis multi-modelo..."):
                emociones_detectadas, metadatos, mensaje = detector.analizar_video_multi_modelo(
                    video_path, cascades_seleccionados, modelos_seleccionados
                )
            
            if emociones_detectadas:
                # Mostrar resultados
                conteo_emociones = Counter(emociones_detectadas)
                total_frames = len(emociones_detectadas)
                emocion_dominante = conteo_emociones.most_common(1)[0][0]
                
                st.success(f"✅ {mensaje}")
                
                # Métricas principales
                col_metric1, col_metric2, col_metric3 = st.columns(3)
                with col_metric1:
                    st.metric("🎭 Emoción dominante", emocion_dominante)
                with col_metric2:
                    st.metric("📊 Frames analizados", total_frames)
                with col_metric3:
                    if metadatos and 'confianza_promedio' in metadatos:
                        st.metric("🎯 Confianza promedio", f"{metadatos['confianza_promedio']:.2%}")
                
                # Estadísticas detalladas
                if metadatos and 'estadisticas' in metadatos:
                    with st.expander("📈 Estadísticas del análisis multi-modelo"):
                        stats = metadatos['estadisticas']
                        
                        st.write("**Modelos utilizados:**")
                        for modelo in stats['modelos_usados']:
                            st.write(f"- 🤖 {modelo}")
                        
                        st.write("**Detectores de rostros:**")
                        for cascade in stats['cascades_usados']:
                            st.write(f"- 👤 {cascade}")
                        
                        col_stat1, col_stat2, col_stat3 = st.columns(3)
                        with col_stat1:
                            st.metric("👥 Rostros detectados", stats['rostros_detectados'])
                        with col_stat2:
                            st.metric("🎬 Frames procesados", stats['frames_procesados'])
                        with col_stat3:
                            st.metric("❌ Frames sin rostro", stats['frames_sin_rostro'])
                
                # Gráficos
                df_emociones = pd.DataFrame([
                    {"Emoción": emocion, "Frecuencia": count, "Porcentaje": (count/total_frames)*100}
                    for emocion, count in conteo_emociones.items()
                ])
                
                fig = px.pie(df_emociones, values='Frecuencia', names='Emoción', 
                           title='Distribución de Emociones (Multi-Modelo)')
                st.plotly_chart(fig, use_container_width=True)
                
                # Generar recomendaciones
                with st.spinner("🤖 Generando recomendaciones personalizadas..."):
                    prompt = generar_prompt(emocion_dominante, contexto_situacion)
                    guia_ia = obtener_guia_de_ia(prompt)
                
                st.header("💡 Recomendaciones Personalizadas")
                st.markdown("---")
                st.markdown(guia_ia)
                
                # Guardar registro
                log_path = guardar_interaccion(nombre_usuario, emocion_dominante, contexto_situacion, guia_ia)
                st.success(f"📋 Registro guardado en: {log_path}")
                
            else:
                st.error("❌ No se pudieron detectar emociones en el video")
            
            # Limpiar archivo temporal
            os.unlink(video_path)
        
        elif uploaded_file is None:
            st.info("📤 Por favor, sube un video para comenzar el análisis")
        elif not contexto_situacion:
            st.info("✏️ Por favor, describe el contexto de la situación")
        elif not nombre_usuario:
            st.info("👤 Por favor, ingresa tu nombre en la barra lateral")

    # Footer
    st.markdown("---")
    st.markdown("🔬 **Sistema Multi-Modelo v3.0** | 🤖 Soporte para múltiples algoritmos | 🎯 Especializado en Autismo")

if __name__ == "__main__":
    main()