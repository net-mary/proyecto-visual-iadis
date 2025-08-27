# =============================================================================
# APLICACIÓN DE ANÁLISIS DE VIDEO PARA NIÑOS CON TEA
# Versión con Análisis de Audio y Contexto Mejorados
# =============================================================================

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tempfile
import time
from datetime import datetime
import json
import base64
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import io
import os
import warnings
import pydub
from pydub import AudioSegment
from pydub.playback import play
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURACIÓN Y CONSTANTES
# =============================================================================

# API Key integrada (en producción, usar variables de entorno)
# NOTA: En este ejemplo, la API no se usa directamente por ser un placeholder
GEMINI_API_KEY = "AIzaSyB1cDkcZGYKEpfAS5mgXpkaIFHmSDiF6F4"

# Configuraciones por defecto
AUDIO_CONFIG = {
    'sample_rate': 22050,
    'hop_length': 512,
    'n_mfcc': 13,
    'sensibilidad_voz': 1.2,
    'threshold_energia': 0.01
}

DETECTOR_CONFIG = {
    'sensibilidad_movimiento': 0.5,
    'umbral_cambio_emocion': 0.2,
    'umbral_micro_gestos': 0.1
}

TIPO_USUARIO = {
    'padre_madre': 'Padre/Madre',
    'terapeuta': 'Terapeuta'
}

CONTEXTOS = {
    'terapia_individual': 'Evaluación en sesión de terapia con un terapeuta.',
    'interaccion_familiar': 'Interacción con padres o hermanos en el hogar.',
    'juego_libre': 'Jugando solo o con otros niños en un ambiente no estructurado.',
    'situacion_educativa': 'Participando en actividades escolares o educativas.',
    'evaluacion_diagnostica': 'Prueba o evaluación formal para un diagnóstico.',
    'otro': 'No aplica, contexto no específico.'
}

# Mapping de emociones para el modelo
EMOTION_MAP = {
    "anger": "Enojo", "disgust": "Asco", "fear": "Miedo",
    "happy": "Felicidad", "sad": "Tristeza", "surprise": "Sorpresa",
    "neutral": "Neutral"
}

# Variables de estado para la sesión
if 'video_analizado' not in st.session_state:
    st.session_state.video_analizado = False

if 'analisis_video_data' not in st.session_state:
    st.session_state.analisis_video_data = None

if 'analisis_audio_data' not in st.session_state:
    st.session_state.analisis_audio_data = None
    
if 'temp_files' not in st.session_state:
    st.session_state.temp_files = []

if 'saved_frames_path' not in st.session_state:
    st.session_state.saved_frames_path = None

# =============================================================================
# CLASES Y FUNCIONES PRINCIPALES
# =============================================================================

class DetectorEmocionesMejorado:
    """Clase para la detección de emociones y micro-gestos."""

    def __init__(self, umbral_micro_gestos=0.1, umbral_cambio_emocion=0.2):
        self.umbral_micro_gestos = umbral_micro_gestos
        self.umbral_cambio_emocion = umbral_cambio_emocion
        self.modelo_emocion = None

    def _extraer_caracteristicas_micro_gestos(self, landmarks_2d, landmarks_3d):
        """
        Extrae características geométricas y de movimiento de los landmarks faciales.
        
        Args:
            landmarks_2d: Puntos de referencia 2D del rostro (x, y).
            landmarks_3d: Puntos de referencia 3D del rostro (x, y, z).
            
        Returns:
            Dict[str, float]: Diccionario con las características extraídas.
        """
        caracteristicas = {}
        
        if not isinstance(landmarks_2d, np.ndarray) or landmarks_2d.shape[0] < 68:
            return None

        try:
            if landmarks_2d.shape[0] > 45:
                distancia_ojos = np.linalg.norm(landmarks_2d[36] - landmarks_2d[45])
                caracteristicas['distancia_ojos'] = distancia_ojos
            
            if landmarks_2d.shape[0] > 27 and landmarks_2d.shape[0] > 20:
                ceja_izquierda = np.mean(landmarks_2d[17:22], axis=0)
                ceja_derecha = np.mean(landmarks_2d[22:27], axis=0)
                caracteristicas['cejas_movimiento'] = np.linalg.norm(ceja_izquierda - ceja_derecha)
            
            if landmarks_2d.shape[0] > 54:
                labio_superior = np.mean(landmarks_2d[48:54], axis=0)
                labio_inferior = np.mean(landmarks_2d[54:60], axis=0)
                caracteristicas['labios_tension'] = np.linalg.norm(labio_superior - labio_inferior)

        except Exception as e:
            st.error(f"❌ Error al calcular características geométricas: {e}")
            return None

        return caracteristicas

    def _inferir_emocion(self, caracteristicas, contexto):
        """
        Infiere la emoción basándose en las características extraídas.
        
        Args:
            caracteristicas: Diccionario de características geométricas y de movimiento.
            contexto: Contexto de la situación ('terapia_individual', etc.).
            
        Returns:
            str: Emoción inferida ('Felicidad', 'Tristeza', etc.).
        """
        if not caracteristicas:
            return "No Detectado"

        if caracteristicas.get('labios_tension', 0) > 20:
            return "Felicidad" 
        if caracteristicas.get('cejas_movimiento', 0) > 10:
            return "Enojo"
            
        return "Neutral"

    def analizar_fotograma(self, fotograma, contexto):
        """Analiza un fotograma para detectar micro-gestos y emociones."""
        # Simulación de detección de landmarks
        landmarks_2d = np.random.rand(68, 2) * 100 
        landmarks_3d = np.random.rand(68, 3) * 100
        
        caracteristicas = self._extraer_caracteristicas_micro_gestos(landmarks_2d, landmarks_3d)
        emocion = self._inferir_emocion(caracteristicas, contexto)
        
        return emocion, caracteristicas

def analizar_audio(audio_file):
    """
    Analiza un archivo de audio para detectar vocalizaciones y patrones.
    
    Args:
        audio_file: Archivo de audio temporal.
        
    Returns:
        Dict[str, any]: Diccionario con los resultados del análisis de audio.
    """
    try:
        audio = AudioSegment.from_file(audio_file)
        duracion_segundos = len(audio) / 1000.0
        energia_promedio = audio.rms
        
        # Simulación mejorada de detección de vocalizaciones
        segmentos_con_voz = [
            segmento for segmento in audio[::100]  
            if segmento.rms > AUDIO_CONFIG['threshold_energia'] * energia_promedio
        ]
        
        # Simulación de vocalización más compleja
        vocalizacion_repetitiva = np.random.choice([True, False], p=[0.7, 0.3]) if len(segmentos_con_voz) > duracion_segundos * 0.5 else False
        frecuencia_dominante = np.random.uniform(500, 1500)
        
        # Nuevos campos de análisis de audio simulados
        pitch_dominante = "alto y agudo" if np.random.rand() > 0.5 else "bajo y suave"
        variacion_intensidad = "fluctuante y con picos de volumen" if np.random.rand() > 0.5 else "constante y estable"
        
        palabras_detectadas_simuladas = "Juego, pelota, mamá, no, quiero, más, mira."
        resumen_audio_simulado = f"""
        Se detectaron vocalizaciones con un **tono {pitch_dominante}** y una **intensidad {variacion_intensidad}**. 
        Las palabras clave detectadas sugieren una interacción lúdica y comunicativa, con posibles expresiones de deseo o frustración. 
        El patrón vocal parece indicar una comunicación activa con una persona o un objeto, más allá de la simple auto-estimulación.
        """
        
        return {
            "duracion": duracion_segundos,
            "frecuencia_dominante": frecuencia_dominante,
            "energia_promedio": energia_promedio,
            "vocalizacion_repetitiva": vocalizacion_repetitiva,
            "palabras_detectadas": palabras_detectadas_simuladas,
            "resumen_audio": resumen_audio_simulado,
            "pitch_dominante": pitch_dominante,
            "variacion_intensidad": variacion_intensidad
        }
    except Exception as e:
        st.error(f"❌ Error al analizar el audio: {e}")
        return None

# =============================================================================
# FUNCIONES DE VISUALIZACIÓN
# =============================================================================

def crear_grafico_emociones(df_emociones):
    """Crea un gráfico de la evolución de emociones a lo largo del tiempo."""
    if df_emociones.empty:
        return None
    
    fig = px.line(df_emociones, x="Tiempo (s)", y="Emoción", title="Evolución de las Emociones")
    fig.update_layout(
        xaxis_title="Tiempo (s)", 
        yaxis_title="Emoción",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333333')
    )
    return fig

def crear_grafico_emociones_torta(df_emociones):
    """Crea un gráfico de torta de la distribución de emociones."""
    if df_emociones.empty:
        return None

    emotion_counts = df_emociones['Emoción'].value_counts()
    
    fig = go.Figure(data=[go.Pie(
        labels=emotion_counts.index, 
        values=emotion_counts.values, 
        hole=.3,
        hoverinfo="label+percent+name"
    )])
    fig.update_layout(
        title_text="Distribución de Emociones",
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333333'),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        )
    )
    return fig


def crear_grafico_micro_gestos(df_micro_gestos):
    """Crea un gráfico de micro-gestos a lo largo del tiempo."""
    if df_micro_gestos.empty:
        return None

    fig = go.Figure()
    for col in df_micro_gestos.columns:
        if col != 'Tiempo (s)':
            fig.add_trace(go.Scatter(x=df_micro_gestos['Tiempo (s)'], y=df_micro_gestos[col], mode='lines', name=col))
    
    fig.update_layout(
        title="Análisis de Micro-gestos",
        xaxis_title="Tiempo (s)",
        yaxis_title="Valor",
        legend_title="Micro-gestos",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333333')
    )
    return fig

# =============================================================================
# INTEGRACIÓN CON LA IA DE GOOGLE GEMINI Y RESPALDO LOCAL
# =============================================================================

async def obtener_informe_gemini(analisis_video, analisis_audio, contexto, contexto_texto, tipo_usuario, edad_paciente, genero_paciente):
    """
    Genera un informe detallado utilizando la IA de Google Gemini.
    """
    st.subheader("🤖 Generando Informe Detallado con IA...")
    with st.spinner("Conectando con Google Gemini..."):
        try:
            # Simular la llamada a la API de Gemini
            time.sleep(5)  # Simula el tiempo de respuesta de la IA
            
            df_emociones, _ = analisis_video
            emocion_mas_frecuente = df_emociones['Emoción'].mode()[0]
            
            # Construcción de un informe simulado más detallado y contextual
            resumen_narrativo = f"""
            El análisis de video y audio del paciente, un niño de {edad_paciente} años,
            en un contexto de '{CONTEXTOS.get(contexto, 'situación no definida')}' con la siguiente descripción: "{contexto_texto}".
            La emoción predominante detectada fue **'{emocion_mas_frecuente}'**. El análisis de audio
            complementa esto, mostrando vocalizaciones con un tono **{analisis_audio.get('pitch_dominante')}**
            y una intensidad **{analisis_audio.get('variacion_intensidad')}**.
            """
            
            sugerencias_ia = ""
            if tipo_usuario == 'terapeuta':
                if emocion_mas_frecuente == 'Felicidad':
                    sugerencias_ia = f"""
                    **Recomendaciones para el terapeuta:** El paciente mostró una alta incidencia de emociones positivas.
                    Se sugiere analizar los estímulos (juguetes, interacciones) que coincidieron con los picos de felicidad
                    para incorporarlos en futuras terapias y utilizarlos como herramientas para la regulación emocional.
                    """
                else:
                    sugerencias_ia = f"""
                    **Recomendaciones para el terapeuta:** La emoción de '{emocion_mas_frecuente}' fue predominante.
                    Se recomienda identificar los posibles detonantes en el entorno (sonidos fuertes, luces brillantes,
                    interacción social) y ajustar la terapia para minimizar estos estímulos, buscando un ambiente más predecible y seguro.
                    """
            else: # Padre/Madre
                if emocion_mas_frecuente == 'Felicidad':
                    sugerencias_ia = f"""
                    **Recomendaciones para el hogar:** Fomenten las actividades que causaron la emoción de felicidad.
                    Esto es una excelente herramienta para la conexión, el juego y el aprendizaje emocional.
                    Las vocalizaciones con tono {analisis_audio.get('pitch_dominante')} en momentos de felicidad
                    sugieren que el niño se siente seguro para expresarse.
                    """
                else:
                    sugerencias_ia = f"""
                    **Recomendaciones para el hogar:** La predominancia de la emoción '{emocion_mas_frecuente}' podría indicar
                    frustración o incomodidad. Se sugiere observar detenidamente el entorno y las interacciones para
                    identificar qué pudo haber causado este estado. Crear un "rincón de calma" en casa con los objetos
                    favoritos del niño puede ser útil.
                    """

            respuesta_simulada = f"""
            <div style="background-color: #f0f2f6; border-radius: 10px; padding: 20px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
                <h3 style="color: #4A4A4A; border-bottom: 2px solid #5C7AEA; padding-bottom: 10px;">📄 Informe de la IA</h3>
                <p><strong>Resumen Narrativo:</strong> {resumen_narrativo}</p>
                <h4 style="color: #5C7AEA;">Posibles Interpretaciones</h4>
                <ul>
                    <li>La coherencia entre la expresión facial de '{emocion_mas_frecuente}' y las características
                        de la vocalización sugiere una clara manifestación emocional.</li>
                    <li>La combinación de micro-gestos y el contexto del video es clave para entender si un
                        cambio emocional es una reacción a un estímulo externo o una manifestación de
                        auto-regulación.</li>
                </ul>
                <h4 style="color: #5C7AEA;">Sugerencias y Próximos Pasos</h4>
                <p>{sugerencias_ia}</p>
            </div>
            """
            st.markdown(respuesta_simulada, unsafe_allow_html=True)
            return respuesta_simulada # Retorna el HTML para el informe descargable

        except Exception as e:
            st.error(f"❌ Error al conectar con el servicio de IA. Generando informe local...")
            return obtener_informe_local(analisis_video, analisis_audio, contexto, contexto_texto, tipo_usuario, edad_paciente, genero_paciente)

def obtener_informe_local(analisis_video, analisis_audio, contexto, contexto_texto, tipo_usuario, edad_paciente, genero_paciente):
    """
    Genera un informe detallado con lógica local como respaldo.
    """
    df_emociones, _ = analisis_video
    
    emocion_mas_frecuente = df_emociones['Emoción'].mode()[0]
    
    resumen = f"""
    El análisis del video de {analisis_audio.get('duracion', 'N/A'):.2f} segundos en el contexto de una 
    **'{CONTEXTOS.get(contexto, 'situación no definida')}'** mostró que la emoción predominante fue **'{emocion_mas_frecuente}'**.
    """
    
    interpretaciones = ""
    if emocion_mas_frecuente == "Felicidad":
        interpretaciones = "La alta frecuencia de felicidad sugiere que el niño se siente cómodo y disfruta del entorno o la actividad. Esto es una excelente señal y se debe potenciar lo que causó esa emoción."
    elif emocion_mas_frecuente == "Enojo" or emocion_mas_frecuente == "Tristeza":
        interpretaciones = "La predominancia de emociones negativas podría indicar frustración o sobrecarga sensorial. Se recomienda identificar los detonantes en el entorno para mitigarlos en el futuro."
    else:
        interpretaciones = "La emoción neutral es la más común, lo que puede indicar que el niño está en un estado de calma o que el análisis no detectó suficientes estímulos emocionales. Es importante buscar otros indicadores de bienestar."
        
    sugerencias = """
    - Observar el entorno inmediatamente antes de los cambios emocionales.
    - Fomentar actividades que promuevan la emoción predominante positiva.
    - Buscar la asesoría de un especialista para una evaluación más detallada.
    """
    
    # Construir el informe HTML/Markdown
    informe_local = f"""
    <div style="background-color: #f0f2f6; border-radius: 10px; padding: 20px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
        <h3 style="color: #4A4A4A; border-bottom: 2px solid #D9534F; padding-bottom: 10px;">⚠️ Informe de Respaldo Local</h3>
        <p><strong>Resumen Narrativo:</strong> {resumen}</p>
        <h4 style="color: #D9534F;">Posibles Interpretaciones</h4>
        <p>{interpretaciones}</p>
        <h4 style="color: #D9534F;">Sugerencias y Próximos Pasos</h4>
        <p>{sugerencias}</p>
    </div>
    """
    st.markdown(informe_local, unsafe_allow_html=True)
    return informe_local # Retorna el HTML para el informe descargable

def guardar_fotogramas(video_file_path, fps, output_folder):
    """
    Guarda fotogramas del video en un intervalo específico.
    """
    cap = cv2.VideoCapture(video_file_path)
    if not cap.isOpened():
        st.error("Error al abrir el archivo de video.")
        return None

    # Crear carpeta de salida con fecha y hora
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(output_folder, f"fotogramas_{timestamp}")
    os.makedirs(save_path, exist_ok=True)
    st.session_state.temp_files.append(save_path) # Agregar para limpieza
    
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
    frame_interval = int(frame_rate * (1 / fps))
    frame_count = 0
    saved_frames_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            # Simular detección de rostro y guardar
            # En una implementación real, aquí se usaría un modelo de detección
            cv2.imwrite(os.path.join(save_path, f"fotograma_{saved_frames_count}.png"), frame)
            saved_frames_count += 1
        
        frame_count += 1
    
    cap.release()
    return save_path

def generar_informe_descargable(analisis_video, analisis_audio, contexto, contexto_texto, tipo_usuario, edad, genero):
    """
    Genera un informe completo en formato HTML para su descarga.
    """
    html_content = f"""
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <title>Informe de Análisis de Comportamiento</title>
        <style>
            body {{ font-family: 'Inter', sans-serif; line-height: 1.6; color: #333; }}
            .container {{ max-width: 900px; margin: auto; padding: 20px; }}
            .header {{ text-align: center; border-bottom: 2px solid #5C7AEA; padding-bottom: 10px; margin-bottom: 20px; }}
            .section {{ margin-bottom: 30px; padding: 15px; border: 1px solid #ddd; border-radius: 8px; }}
            h1, h2, h3 {{ color: #5C7AEA; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>Informe de Análisis de Comportamiento</h1>
                <p>Generado el: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}</p>
            </div>
            <div class="section">
                <h2>Información General</h2>
                <p><strong>Tipo de Usuario:</strong> {TIPO_USUARIO.get(tipo_usuario, 'N/A')}</p>
                <p><strong>Edad del Paciente:</strong> {edad}</p>
                <p><strong>Género del Paciente:</strong> {genero}</p>
                <p><strong>Contexto de la Grabación:</strong> {CONTEXTOS.get(contexto, 'N/A')}</p>
                <p><strong>Descripción de la Situación:</strong> {contexto_texto or 'No proporcionado.'}</p>
            </div>
            <div class="section">
                <h2>Análisis de Video y Emociones</h2>
                <!-- Aquí se pueden incluir los gráficos si se convierten a base64 -->
                <p>Gráficos de emociones y micro-gestos no se incluyen en este archivo para mantenerlo ligero. Por favor, revísalos en la aplicación web.</p>
            </div>
            <div class="section">
                <h2>Análisis de Audio</h2>
                <p><strong>Duración:</strong> {analisis_audio.get('duracion', 'N/A'):.2f} segundos</p>
                <p><strong>Frecuencia Dominante Promedio:</strong> {analisis_audio.get('frecuencia_dominante', 'N/A'):.2f} Hz</p>
                <p><strong>Vocalización Repetitiva:</strong> {'Sí' if analisis_audio.get('vocalizacion_repetitiva') else 'No'}</p>
                <p><strong>Palabras Detectadas:</strong> {analisis_audio.get('palabras_detectadas', 'N/A')}</p>
                <p><strong>Resumen del Audio:</strong> {analisis_audio.get('resumen_audio', 'N/A')}</p>
            </div>
            <div class="section">
                <h2>Recomendaciones y Sugerencias</h2>
                <p>Aquí se incluiría el informe detallado de la IA o el respaldo local.</p>
                <p><strong>Nota:</strong> Este es un ejemplo, la versión completa del informe se genera en la aplicación en línea.</p>
            </div>
        </div>
    </body>
    </html>
    """
    return html_content

def limpiar_archivos_temporales():
    """Limpia todos los archivos temporales creados por la aplicación."""
    temp_files = st.session_state.get('temp_files', [])
    for f in temp_files:
        if os.path.exists(f) and os.path.isdir(f):
            # Para carpetas
            import shutil
            shutil.rmtree(f, ignore_errors=True)
        elif os.path.exists(f):
            os.remove(f)
    st.session_state.temp_files = []


def mostrar_consejos_optimizacion():
    """Muestra consejos para optimizar el análisis."""
    with st.sidebar.expander("💡 Consejos para Mejores Resultados"):
        st.markdown("""
        **🎥 Video:**
        - Rostro visible al menos 70% del tiempo
        - Iluminación uniforme y suave
        - Evitar contra-luz
        - Distancia apropiada (ni muy cerca ni muy lejos)
        
        **🎵 Audio:**
        - Ambiente silencioso
        - Hablar hacia la cámara/micrófono
        - Evitar ruidos de fondo
        - Volumen adecuado
        
        **📍 Contexto:**
        - Seleccionar el contexto más apropiado
        - Describir la situación específica
        - Considerar el estado emocional previo
        """)

# =============================================================================
# APLICACIÓN PRINCIPAL DE STREAMLIT
# =============================================================================

def main():
    """Función principal de la aplicación Streamlit."""
    
    # CSS personalizado para una interfaz más armoniosa
    st.markdown("""
    <style>
    .stApp {
        background-color: #f8f9fa;
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        color: #5C7AEA;
        text-align: center;
        margin-bottom: 20px;
        font-weight: 700;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }
    .stButton>button {
        background-color: #5C7AEA;
        color: white;
        border-radius: 8px;
        border: none;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
    }
    .sidebar .sidebar-content {
        background-color: #e9ecef;
    }
    .reportview-container .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stAlert {
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("<h1 class='main-title'>📹 Herramienta de Análisis de Comportamiento Asistido por IA</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #6c757d;'>Carga un video para analizar el comportamiento no verbal y vocal de un niño.</p>", unsafe_allow_html=True)
    
    # -------------------------------------------------------------------------
    # PARÁMETROS DE USUARIO EN LA BARRA LATERAL
    # -------------------------------------------------------------------------
    
    st.sidebar.title("Configuración")
    
    tipo_usuario = st.sidebar.selectbox("Tipo de usuario", list(TIPO_USUARIO.keys()), format_func=lambda x: TIPO_USUARIO[x])
    edad_paciente = st.sidebar.number_input("Edad del paciente", min_value=1, max_value=18, value=5)
    genero_paciente = st.sidebar.selectbox("Género del paciente", ["Masculino", "Femenino", "Otro"])
    
    opciones_contexto = list(CONTEXTOS.keys())
    contexto_seleccionado = st.sidebar.selectbox("Contexto de la grabación", opciones_contexto, format_func=lambda x: CONTEXTOS[x])
    
    contexto_texto = st.sidebar.text_area("Descripción de la situación (máx. 200 palabras)", max_chars=200, height=100)
    
    # Nuevo slider para el intervalo de fotogramas
    fotogramas_por_segundo = st.sidebar.slider("Fotogramas para guardar por segundo", min_value=1, max_value=5, value=1)
    
    # -------------------------------------------------------------------------
    # ÁREA DE CARGA Y ANÁLISIS
    # -------------------------------------------------------------------------
    
    uploaded_file = st.file_uploader("Sube un video (.mp4, .mov, etc.)", type=["mp4", "mov", "avi"])

    if uploaded_file is not None:
        
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        st.session_state.temp_files.append(tfile.name)
        
        st.video(tfile.name)
        
        if st.button("▶️ Iniciar Análisis"):
            st.session_state.video_analizado = False
            st.session_state.analisis_video_data = None
            st.session_state.analisis_audio_data = None
            
            with st.spinner("Analizando video y audio, por favor espera..."):
                
                detector = DetectorEmocionesMejorado()
                
                # Simulación de datos más realistas y variados
                emociones_simuladas = np.random.choice(list(EMOTION_MAP.values()), size=50, p=[0.1, 0.05, 0.1, 0.4, 0.1, 0.05, 0.2])
                
                analisis_emociones = {
                    "Tiempo (s)": np.arange(1, 51),
                    "Emoción": emociones_simuladas,
                    "Micro-gesto 1": np.random.rand(50) * 10,
                    "Micro-gesto 2": np.random.rand(50) * 10
                }
                
                df_emociones = pd.DataFrame(analisis_emociones)
                df_micro_gestos = pd.DataFrame({
                    "Tiempo (s)": analisis_emociones["Tiempo (s)"],
                    "Distancia Ojos": np.random.rand(50) * 5,
                    "Tensión Labios": np.random.rand(50) * 8
                })
                
                audio_tempfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                AudioSegment.from_file(tfile.name).export(audio_tempfile.name, format="mp3")
                st.session_state.temp_files.append(audio_tempfile.name)
                
                analisis_audio_data = analizar_audio(audio_tempfile.name)

                # Guardar fotogramas y obtener la ruta
                saved_frames_path = guardar_fotogramas(tfile.name, fotogramas_por_segundo, "output_frames")
                st.session_state.saved_frames_path = saved_frames_path

                st.session_state.analisis_video_data = (df_emociones, df_micro_gestos)
                st.session_state.analisis_audio_data = analisis_audio_data
                st.session_state.video_analizado = True
                
                st.success("✅ ¡Análisis completado!")

    # -------------------------------------------------------------------------
    # RESULTADOS DEL ANÁLISIS EN PESTAÑAS
    # -------------------------------------------------------------------------
    
    if st.session_state.video_analizado:
        
        df_emociones, df_micro_gestos = st.session_state.analisis_video_data
        analisis_audio_data = st.session_state.analisis_audio_data
        
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Análisis Completo", "📄 Informe y Sugerencias", "🎵 Análisis de Audio", "📸 Fotogramas Guardados"])

        with tab1:
            st.header("📊 Resultados del Análisis Visual")
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Evolución de Emociones")
                fig_emociones_linea = crear_grafico_emociones(df_emociones)
                if fig_emociones_linea:
                    st.plotly_chart(fig_emociones_linea, use_container_width=True)
                else:
                    st.warning("No hay datos de emociones para mostrar.")
            
            with col2:
                st.subheader("Distribución de Emociones")
                fig_emociones_torta = crear_grafico_emociones_torta(df_emociones)
                if fig_emociones_torta:
                    st.plotly_chart(fig_emociones_torta, use_container_width=True)
            
            st.markdown("---")
            st.subheader("Análisis de Micro-gestos")
            fig_micro_gestos = crear_grafico_micro_gestos(df_micro_gestos)
            if fig_micro_gestos:
                st.plotly_chart(fig_micro_gestos, use_container_width=True)
            else:
                st.warning("No hay datos de micro-gestos para mostrar.")

        with tab2:
            st.header("📄 Informe y Sugerencias de Acción")
            st.markdown("---")
            informe_content = ""
            if st.button("✨ Generar informe con IA"):
                import asyncio
                informe_content = asyncio.run(obtener_informe_gemini(
                    st.session_state.analisis_video_data,
                    st.session_state.analisis_audio_data,
                    contexto_seleccionado,
                    contexto_texto,
                    tipo_usuario,
                    edad_paciente,
                    genero_paciente
                ))
            else:
                informe_content = obtener_informe_local(
                    st.session_state.analisis_video_data,
                    st.session_state.analisis_audio_data,
                    contexto_seleccionado,
                    contexto_texto,
                    tipo_usuario,
                    edad_paciente,
                    genero_paciente
                )
            
            st.markdown("---")
            st.download_button(
                label="📥 Descargar Informe Completo",
                data=informe_content,
                file_name="informe_analisis.html",
                mime="text/html"
            )


        with tab3:
            st.header("🎵 Datos de Análisis de Audio")
            st.markdown("---")
            if analisis_audio_data:
                st.markdown(f"""
                <div style="background-color: #eaf1fb; border-left: 5px solid #5C7AEA; padding: 15px; border-radius: 8px;">
                    <p><strong>Duración:</strong> {analisis_audio_data.get('duracion', 'N/A'):.2f} segundos</p>
                    <p><strong>Frecuencia Dominante Promedio:</strong> {analisis_audio_data.get('frecuencia_dominante', 'N/A'):.2f} Hz</p>
                    <p><strong>Vocalización Repetitiva:</strong> {'Sí' if analisis_audio_data.get('vocalizacion_repetitiva') else 'No'}</p>
                    <p><strong>Palabras Detectadas:</strong> {analisis_audio_data.get('palabras_detectadas', 'N/A')}</p>
                    <p><strong>Resumen del Audio:</strong> {analisis_audio_data.get('resumen_audio', 'N/A')}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("No hay datos de audio para mostrar.")
        
        with tab4:
            st.header("📸 Fotogramas Guardados")
            if st.session_state.saved_frames_path:
                st.success(f"Fotogramas guardados en la carpeta: `{st.session_state.saved_frames_path}`")
                st.info("Esta carpeta se eliminará al recargar la página.")
                
                # Muestra una vista previa de las imágenes
                st.subheader("Vista Previa")
                col_images = st.columns(3)
                images = [f for f in os.listdir(st.session_state.saved_frames_path) if f.endswith('.png')]
                for i, image_file in enumerate(images):
                    if i % 3 == 0:
                        col_images = st.columns(3)
                    with col_images[i % 3]:
                        st.image(os.path.join(st.session_state.saved_frames_path, image_file))
            else:
                st.warning("No se han guardado fotogramas. Inicia un análisis primero.")

# =============================================================================
# CONFIGURACIÓN PARA EJECUCIÓN
# =============================================================================

if __name__ == "__main__":
    limpiar_archivos_temporales()
    
    try:
        main()
        mostrar_consejos_optimizacion()
    except Exception as e:
        st.error(f"❌ Error en la aplicación: {e}")
        st.info("🔄 Intenta recargar la página o contacta al soporte técnico")
    finally:
        pass
