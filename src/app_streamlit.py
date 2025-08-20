import streamlit as st
import cv2
import os
import tensorflow as tf
import numpy as np
from collections import Counter
import requests
import json
from datetime import datetime
import tempfile
import plotly.express as px
import pandas as pd

# Configuración de la página
st.set_page_config(
    page_title="🧠 Análisis de Emociones Infantiles",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- FUNCIONES DE TU CÓDIGO ORIGINAL ---

def cargar_modelos():
    """Carga los modelos de detección de rostros y emociones"""
    try:
        ruta_modelo_rostro = '../models/haarcascade_frontalface_default.xml'
        ruta_modelo_emociones = '../models/fer2013_mini_XCEPTION.99-0.65.hdf5'
        
        clasificador_rostros = cv2.CascadeClassifier(ruta_modelo_rostro)
        modelo_emociones = tf.keras.models.load_model(ruta_modelo_emociones, compile=False)
        
        return clasificador_rostros, modelo_emociones
    except Exception as e:
        st.error(f"Error cargando modelos: {e}")
        return None, None

def analizar_video(video_path, clasificador_rostros, modelo_emociones):
    """Analiza un video y detecta emociones"""
    etiquetas_emociones = ['Enojado', 'Disgusto', 'Miedo', 'Feliz', 'Triste', 'Sorpresa', 'Neutral']
    emociones_detectadas = []
    
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        return None, "Error: No se pudo abrir el video."
    
    # Barra de progreso
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    progress_bar = st.progress(0)
    frame_count = 0
    
    while True:
        success, frame = video.read()
        if not success:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostros = clasificador_rostros.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30)
        )
        
        if len(rostros) > 0:
            for (x, y, w, h) in rostros:
                rostro_detectado = gray[y:y+h, x:x+w]
                rostro_redimensionado = cv2.resize(rostro_detectado, (64, 64))
                rostro_normalizado = rostro_redimensionado / 255.0
                rostro_modelo = np.expand_dims(rostro_normalizado, axis=0)
                rostro_modelo = np.expand_dims(rostro_modelo, axis=-1)
                
                prediccion = modelo_emociones.predict(rostro_modelo, verbose=0)[0]
                indice_emocion = np.argmax(prediccion)
                emocion_predicha = etiquetas_emociones[indice_emocion]
                emociones_detectadas.append(emocion_predicha)
        
        frame_count += 1
        progress_bar.progress(frame_count / total_frames)
    
    video.release()
    return emociones_detectadas, "Análisis completado exitosamente"

def generar_prompt(emocion_dominante, respuesta_padre):
    """Genera prompt para la IA según la emoción detectada"""
    prompts = {
        "Feliz": f"Un niño autista siente alegría. El padre/cuidador dice que el contexto fue '{respuesta_padre}'. Dame 3 recomendaciones específicas para niños con autismo para fomentar esta emoción positiva y crear rutinas que la refuercen.",
        "Triste": f"Un niño autista siente tristeza. El padre/cuidador dice que la causa fue '{respuesta_padre}'. Dame 3 recomendaciones con ayudas visuales y sensoriales específicas para niños con autismo para ayudarlo a manejar la frustración y tristeza.",
        "Enojado": f"Un niño autista siente enojo. El padre/cuidador dice que la causa fue '{respuesta_padre}'. Dame 3 estrategias específicas para autismo para ayudarlo a autorregularse y expresar su enojo de forma saludable, considerando sensibilidades sensoriales.",
        "Miedo": f"Un niño autista siente miedo. El padre/cuidador dice que el contexto fue '{respuesta_padre}'. Dame 3 técnicas específicas para niños con autismo para manejar la ansiedad y crear sensación de seguridad.",
        "Neutral": f"Un niño autista muestra expresión neutral. El padre/cuidador dice que el contexto fue '{respuesta_padre}'. Dame 3 actividades para estimular la expresión emocional y la comunicación en niños con autismo."
    }
    return prompts.get(emocion_dominante, f"Un niño autista siente {emocion_dominante}. El padre dice que el contexto fue '{respuesta_padre}'. Dame 3 recomendaciones específicas para autismo.")

def obtener_guia_de_ia(prompt):
    """Obtiene recomendaciones de la IA usando Gemini"""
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
    """Guarda la interacción en un archivo de log"""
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

# --- INTERFAZ PRINCIPAL DE STREAMLIT ---

def main():
    # Título principal
    st.title("🧠 Análisis de Emociones para Niños con Autismo")
    st.markdown("### 🎯 Sistema inteligente de detección emocional y recomendaciones personalizadas")
    
    # Sidebar para configuración
    st.sidebar.header("⚙️ Configuración")
    nombre_usuario = st.sidebar.text_input("👤 Nombre del cuidador/terapeuta:", value="")
    
    # Información del niño
    st.sidebar.header("👶 Información del niño")
    edad_nino = st.sidebar.number_input("Edad:", min_value=2, max_value=18, value=6)
    nivel_autismo = st.sidebar.selectbox("Nivel de apoyo:", 
                                        ["Nivel 1 (Apoyo)", "Nivel 2 (Apoyo sustancial)", "Nivel 3 (Apoyo muy sustancial)"])
    
    # Instrucciones
    with st.expander("📋 ¿Cómo usar esta aplicación?"):
        st.markdown("""
        1. **Sube un video** del niño en una situación específica
        2. **Proporciona contexto** sobre lo que estaba pasando
        3. **Espera el análisis** automático de emociones
        4. **Recibe recomendaciones** personalizadas de IA
        5. **Guarda el registro** para seguimiento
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
        st.header("🎯 Análisis y Resultados")
        
        if uploaded_file is not None and contexto_situacion and nombre_usuario:
            # Guardar video temporalmente
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                video_path = tmp_file.name
            
            # Cargar modelos
            with st.spinner("🔄 Cargando modelos de IA..."):
                clasificador_rostros, modelo_emociones = cargar_modelos()
            
            if clasificador_rostros is not None and modelo_emociones is not None:
                # Analizar video
                with st.spinner("🔍 Analizando emociones en el video..."):
                    emociones_detectadas, mensaje = analizar_video(video_path, clasificador_rostros, modelo_emociones)
                
                if emociones_detectadas:
                    # Calcular estadísticas
                    conteo_emociones = Counter(emociones_detectadas)
                    total_frames = len(emociones_detectadas)
                    emocion_dominante = conteo_emociones.most_common(1)[0][0]
                    
                    # Mostrar resultados
                    st.success(f"✅ {mensaje}")
                    st.metric("🎭 Emoción dominante detectada", emocion_dominante)
                    st.metric("📊 Total de frames analizados", total_frames)
                    
                    # Gráfico de emociones
                    if len(conteo_emociones) > 0:
                        df_emociones = pd.DataFrame([
                            {"Emoción": emocion, "Frecuencia": count, "Porcentaje": (count/total_frames)*100}
                            for emocion, count in conteo_emociones.items()
                        ])
                        
                        fig = px.pie(df_emociones, values='Frecuencia', names='Emoción', 
                                   title='Distribución de Emociones Detectadas')
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Generar recomendaciones con IA
                    with st.spinner("🤖 Generando recomendaciones personalizadas..."):
                        prompt = generar_prompt(emocion_dominante, contexto_situacion)
                        guia_ia = obtener_guia_de_ia(prompt)
                    
                    # Mostrar recomendaciones
                    st.header("💡 Recomendaciones Personalizadas")
                    st.markdown("---")
                    st.markdown(guia_ia)
                    
                    # Guardar registro
                    log_path = guardar_interaccion(nombre_usuario, emocion_dominante, contexto_situacion, guia_ia)
                    st.success(f"📋 Registro guardado en: {log_path}")
                    
                    # Descargar resultados
                    resultado_completo = f"""
ANÁLISIS DE EMOCIONES - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
======================================================================

INFORMACIÓN GENERAL:
- Cuidador/Terapeuta: {nombre_usuario}
- Edad del niño: {edad_nino} años
- Nivel de autismo: {nivel_autismo}

CONTEXTO DE LA SITUACIÓN:
{contexto_situacion}

RESULTADOS DEL ANÁLISIS:
- Emoción dominante: {emocion_dominante}
- Total frames analizados: {total_frames}

DISTRIBUCIÓN DE EMOCIONES:
{chr(10).join([f"- {emocion}: {count} frames ({(count/total_frames)*100:.1f}%)" for emocion, count in conteo_emociones.most_common()])}

RECOMENDACIONES PERSONALIZADAS:
{guia_ia}
                    """
                    
                    st.download_button(
                        label="📥 Descargar reporte completo",
                        data=resultado_completo,
                        file_name=f"reporte_emociones_{nombre_usuario}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
                    
                else:
                    st.error("❌ No se pudieron detectar emociones en el video")
            else:
                st.error("❌ Error cargando los modelos de IA")
            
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
    st.markdown("🔬 **Desarrollado para apoyo en terapias de niños con autismo** | 🤖 Potenciado por IA")

if __name__ == "__main__":
    main()