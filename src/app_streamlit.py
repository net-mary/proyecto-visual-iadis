# =============================================================================
# APLICACIÓN DE ANÁLISIS DE VIDEO PARA NIÑOS CON TEA
# Versión Reorganizada y Optimizada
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
from datetime import datetime, timedelta
import json
import base64
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import io
import os
import librosa
import speech_recognition as sr
from moviepy.editor import VideoFileClip
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURACIÓN Y CONSTANTES
# =============================================================================

# API Key integrada (en producción, usar variables de entorno)
GEMINI_API_KEY = "TU_API_KEY_AQUI"  # Reemplazar con tu API key real

# Configuraciones por defecto
AUDIO_CONFIG = {
    'sample_rate': 22050,
    'hop_length': 512,
    'n_mfcc': 13,
    'sensibilidad_voz': 1.2,
    'threshold_energia': 0.01
}

DETECTOR_CONFIG = {
    'sensibilidad_micro_gestos': 1.3,
    'umbral_confusion_reducido': 0.15,
    'peso_contexto': 0.25,
    'calibracion_sutil': True
}

# =============================================================================
# IMPORTACIONES OPCIONALES CON MANEJO DE ERRORES
# =============================================================================

try:
    import google.generativeai as genai
    from google.generativeai.types import HarmCategory, HarmBlockThreshold
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    st.warning("⚠️ Google Generative AI no está instalado. Ejecuta: pip install google-generativeai")

# =============================================================================
# CLASE PARA ANÁLISIS DE AUDIO
# =============================================================================

class AnalizadorAudio:
    """Analizador de audio para detectar patrones de comunicación en niños con autismo"""
    
    def __init__(self, config: Dict = None):
        """Inicializa el analizador de audio"""
        self.recognizer = sr.Recognizer()
        self.config_audio = config or AUDIO_CONFIG.copy()
    
    def extraer_audio_de_video(self, video_path: str) -> Optional[str]:
        """Extrae audio de un archivo de video y lo guarda como WAV"""
        try:
            video = VideoFileClip(video_path)
            audio_path = video_path.replace('.mp4', '_audio.wav').replace('.avi', '_audio.wav')
            
            # Extraer audio con configuración optimizada para voz infantil
            audio = video.audio
            audio.write_audiofile(audio_path, verbose=False, logger=None)
            video.close()
            
            return audio_path
        except Exception as e:
            st.error(f"❌ Error extrayendo audio: {e}")
            return None
    
    def analizar_patrones_vocales(self, audio_path: str) -> Dict:
        """Analiza patrones vocales específicos de comunicación en autismo"""
        try:
            # Cargar audio
            y, sr = librosa.load(audio_path, sr=self.config_audio['sample_rate'])
            
            # Estructura base de resultados
            resultados = {
                'duracion_total': len(y) / sr,
                'energia_promedio': float(np.mean(librosa.feature.rms(y=y))),
                'variabilidad_energia': float(np.std(librosa.feature.rms(y=y))),
                'patrones_comunicacion': {},
                'momentos_vocalizacion': [],
                'caracteristicas_prosodicas': {}
            }
            
            # Detectar momentos de vocalización
            resultados['momentos_vocalizacion'] = self._detectar_vocalizaciones(y, sr)
            
            # Análisis de características prosódicas
            if len(y) > sr:  # Solo si hay suficiente audio
                resultados['caracteristicas_prosodicas'] = self._analizar_prosodia(y, sr)
                resultados['patrones_comunicacion'] = self._detectar_patrones_repetitivos(y, sr)
            
            return resultados
            
        except Exception as e:
            st.error(f"❌ Error en análisis de audio: {e}")
            return {}
    
    def _detectar_vocalizaciones(self, y: np.ndarray, sr: int) -> List[Dict]:
        """Detecta segmentos con actividad vocal"""
        frames = librosa.util.frame(y, frame_length=2048, hop_length=512)
        energia_frames = np.mean(frames**2, axis=0)
        
        # Identificar segmentos con actividad vocal
        threshold = np.percentile(energia_frames, 70)  # Más sensible para niños
        momentos_activos = energia_frames > threshold
        
        segmentos_vocales = []
        inicio_segmento = None
        
        for i, activo in enumerate(momentos_activos):
            tiempo_actual = i * 512 / sr
            
            if activo and inicio_segmento is None:
                inicio_segmento = tiempo_actual
            elif not activo and inicio_segmento is not None:
                if tiempo_actual - inicio_segmento > 0.3:  # Mínimo 0.3s
                    segmentos_vocales.append({
                        'inicio': inicio_segmento,
                        'fin': tiempo_actual,
                        'duracion': tiempo_actual - inicio_segmento
                    })
                inicio_segmento = None
        
        return segmentos_vocales
    
    def _analizar_prosodia(self, y: np.ndarray, sr: int) -> Dict:
        """Analiza características prosódicas del audio"""
        caracteristicas = {}
        
        try:
            # Frecuencia fundamental (pitch)
            f0 = librosa.piptrack(y=y, sr=sr, threshold=0.1, fmin=50, fmax=400)
            f0_values = []
            
            for t in range(f0.shape[1]):
                index = f0[1][:, t].argmax()
                pitch = f0[0][index, t]
                if pitch > 0:
                    f0_values.append(pitch)
            
            if f0_values:
                caracteristicas.update({
                    'pitch_promedio': float(np.mean(f0_values)),
                    'pitch_variabilidad': float(np.std(f0_values)),
                    'pitch_rango': float(np.max(f0_values) - np.min(f0_values))
                })
            
            # MFCC para análisis de calidad vocal
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            caracteristicas['mfcc_promedio'] = np.mean(mfccs, axis=1).tolist()
            
        except Exception as e:
            st.warning(f"⚠️ Error en análisis prosódico: {e}")
        
        return caracteristicas
    
    def _detectar_patrones_repetitivos(self, y: np.ndarray, sr: int) -> Dict:
        """Detecta patrones repetitivos que pueden indicar ecolalia"""
        patrones = {
            'segmentos_similares': 0,
            'nivel_repeticion': 0.0,
            'patrones_identificados': []
        }
        
        try:
            # Dividir audio en segmentos
            ventana_seg = 2 * sr  # 2 segundos
            segmentos = []
            
            for i in range(0, len(y) - ventana_seg, ventana_seg // 2):
                segmento = y[i:i + ventana_seg]
                if np.mean(segmento**2) > 0.001:  # Solo segmentos con energía
                    mfcc_seg = librosa.feature.mfcc(y=segmento, sr=sr, n_mfcc=12)
                    segmentos.append(np.mean(mfcc_seg, axis=1))
            
            # Comparar segmentos para encontrar similitudes
            similaridades = []
            for i in range(len(segmentos)):
                for j in range(i+1, len(segmentos)):
                    # Correlación entre MFCCs
                    correlacion = np.corrcoef(segmentos[i], segmentos[j])[0, 1]
                    if not np.isnan(correlacion) and correlacion > 0.7:  # Alta similitud
                        similaridades.append(correlacion)
                        patrones['segmentos_similares'] += 1
            
            if similaridades:
                patrones['nivel_repeticion'] = float(np.mean(similaridades))
            
        except Exception as e:
            st.warning(f"⚠️ Error detectando patrones repetitivos: {e}")
        
        return patrones
    
    def transcribir_audio(self, audio_path: str) -> Dict:
        """Intenta transcribir el audio para detectar palabras y frases"""
        transcripcion = {
            'texto_detectado': "",
            'confianza': 0.0,
            'palabras_identificadas': [],
            'frases_completas': [],
            'idioma_detectado': "es"
        }
        
        try:
            with sr.AudioFile(audio_path) as source:
                # Ajustar para ruido ambiente (importante con niños)
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self.recognizer.record(source)
                
                # Intentar transcripción en español
                try:
                    texto = self.recognizer.recognize_google(
                        audio, 
                        language="es-ES",
                        show_all=False
                    )
                    transcripcion['texto_detectado'] = texto
                    transcripcion['confianza'] = 0.8
                    
                    # Procesar palabras
                    palabras = texto.lower().split()
                    transcripcion['palabras_identificadas'] = palabras
                    
                    # Detectar frases completas
                    if len(palabras) >= 2:
                        transcripcion['frases_completas'] = [texto]
                    
                except sr.UnknownValueError:
                    # Intentar con inglés como respaldo
                    try:
                        texto = self.recognizer.recognize_google(audio, language="en-US")
                        transcripcion.update({
                            'texto_detectado': texto,
                            'idioma_detectado': "en",
                            'confianza': 0.6,
                            'palabras_identificadas': texto.lower().split()
                        })
                    except:
                        transcripcion.update({
                            'texto_detectado': "[Vocalización sin palabras claras detectadas]",
                            'confianza': 0.0
                        })
                
        except Exception as e:
            st.warning(f"⚠️ Error en transcripción: {e}")
            transcripcion['texto_detectado'] = "[Error en transcripción]"
        
        return transcripcion

# =============================================================================
# CLASE PARA DETECCIÓN DE EMOCIONES
# =============================================================================

class DetectorEmocionesMejorado:
    """Detector de emociones optimizado para análisis de video en niños con TEA"""
    
    def __init__(self, config: Dict = None):
        """Inicializa el detector de emociones"""
        self.config_autista = config or DETECTOR_CONFIG.copy()
        self.face_cascade = None
        self.contextos_predefinidos = self._definir_contextos()
        self._init_face_detection()
    
    def _definir_contextos(self) -> Dict:
        """Define los contextos predefinidos para el análisis"""
        return {
            'terapia_individual': {
                'peso_positivo': 1.2, 'peso_negativo': 0.8,
                'sensibilidad_feliz': 1.3, 'sensibilidad_miedo': 1.4,
                'patron_esperado': 'progresivo_positivo'
            },
            'evaluacion_diagnostica': {
                'peso_positivo': 0.9, 'peso_negativo': 1.2,
                'sensibilidad_ansiedad': 1.5, 'sensibilidad_neutral': 1.1,
                'patron_esperado': 'variabilidad_alta'
            },
            'juego_libre': {
                'peso_positivo': 1.4, 'peso_negativo': 0.7,
                'sensibilidad_feliz': 1.5, 'sensibilidad_sorpresa': 1.3,
                'patron_esperado': 'emociones_intensas'
            },
            'actividad_estructurada': {
                'peso_positivo': 1.1, 'peso_negativo': 1.1,
                'sensibilidad_concentracion': 1.3, 'sensibilidad_frustracion': 1.2,
                'patron_esperado': 'estabilidad_emocional'
            },
            'interaccion_social': {
                'peso_positivo': 1.0, 'peso_negativo': 1.3,
                'sensibilidad_miedo': 1.4, 'sensibilidad_ansiedad': 1.3,
                'patron_esperado': 'adaptacion_gradual'
            },
            'actividad_casa': {
                'peso_positivo': 1.2, 'peso_negativo': 0.9,
                'sensibilidad_feliz': 1.4, 'sensibilidad_neutral': 1.2,
                'patron_esperado': 'comodidad_familiar'
            },
            'momento_alimentacion': {
                'peso_positivo': 1.1, 'peso_negativo': 1.3,
                'sensibilidad_disgusto': 1.5, 'sensibilidad_neutral': 1.2,
                'patron_esperado': 'selectividad_alimentaria'
            }
        }
    
    def _init_face_detection(self):
        """Inicializa el detector de rostros"""
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        except:
            st.warning("⚠️ Detector de rostros no disponible. Usando análisis de imagen completa.")
    
    def detectar_rostros(self, frame: np.ndarray) -> List[np.ndarray]:
        """Detecta rostros en un frame"""
        if self.face_cascade is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            return [gray]
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        rostros_detectados = []
        for (x, y, w, h) in faces:
            rostro = gray[y:y+h, x:x+w]
            rostros_detectados.append(rostro)
        
        return rostros_detectados if rostros_detectados else [gray]
    
    def extraer_caracteristicas_micro_gestos(self, rostro_gray: np.ndarray) -> Dict:
        """Extrae características mejoradas para análisis de video"""
        if rostro_gray.size == 0:
            return {}
            
        rostro = cv2.resize(rostro_gray, (112, 112))
        rostro_norm = rostro.astype(np.float32) / 255.0
        
        try:
            caracteristicas = self._extraer_caracteristicas_globales(rostro_norm)
            caracteristicas.update(self._extraer_caracteristicas_regionales(rostro_norm))
            caracteristicas.update(self._extraer_caracteristicas_geometricas(rostro, rostro_norm))
            
        except Exception as e:
            st.error(f"Error en extracción de características: {e}")
            return {}
        
        return caracteristicas
    
    def _extraer_caracteristicas_globales(self, rostro_norm: np.ndarray) -> Dict:
        """Extrae características globales del rostro"""
        return {
            'brillo_promedio': float(np.mean(rostro_norm)),
            'contraste_global': float(np.std(rostro_norm)),
            'intensidad_expresion': float(np.std(rostro_norm))
        }
    
    def _extraer_caracteristicas_regionales(self, rostro_norm: np.ndarray) -> Dict:
        """Extrae características de regiones específicas del rostro"""
        # Definir regiones
        region_cejas = rostro_norm[:28, 16:96]
        region_ojos = rostro_norm[25:55, 20:92]
        region_boca = rostro_norm[70:105, 25:87]
        
        caracteristicas = {}
        
        # Características de cejas
        caracteristicas.update({
            'intensidad_cejas': float(np.mean(region_cejas)),
            'variacion_cejas': float(np.std(region_cejas)),
            'cejas_fruncidas': 1.0 if np.std(region_cejas) > 0.12 else 0.0,
            'cejas_elevadas': 1.0 if np.mean(region_cejas) > 0.55 else 0.0
        })
        
        # Características de ojos
        caracteristicas.update({
            'apertura_ojos': float(np.mean(region_ojos)),
            'tension_periorbitaria': float(np.std(region_ojos)),
            'ojos_entrecerrados': 1.0 if np.mean(region_ojos) < 0.38 else 0.0,
            'ojos_muy_abiertos': 1.0 if np.mean(region_ojos) > 0.62 else 0.0
        })
        
        # Características de boca
        elevacion_esquinas = (
            np.mean(region_boca[:, :15]) + 
            np.mean(region_boca[:, -15:])
        ) / 2 - np.mean(region_boca[:, 30:32])
        
        caracteristicas.update({
            'actividad_bucal': float(np.std(region_boca)),
            'elevacion_esquinas_boca': float(elevacion_esquinas),
            'tension_labial': float(np.std(region_boca)),
            'sonrisa_genuina': 1.0 if elevacion_esquinas > 0.04 else 0.0
        })
        
        return caracteristicas
    
    def _extraer_caracteristicas_geometricas(self, rostro: np.ndarray, rostro_norm: np.ndarray) -> Dict:
        """Extrae características geométricas y de gradientes"""
        caracteristicas = {}
        
        try:
            # Gradientes para tensión muscular
            grad_x = cv2.Sobel(rostro, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(rostro, cv2.CV_64F, 0, 1, ksize=3)
            
            caracteristicas.update({
                'tension_frente': float(np.std(grad_y[:30, :]) / 255.0),
                'tension_mejillas': float(np.std(grad_x[40:80, :]) / 255.0)
            })
            
            # Simetría facial
            mitad_izq = rostro_norm[:, :56]
            mitad_der = np.fliplr(rostro_norm[:, 56:])
            caracteristicas['simetria_facial'] = float(1.0 - np.mean(np.abs(mitad_izq - mitad_der)))
            
        except Exception as e:
            st.warning(f"⚠️ Error en características geométricas: {e}")
        
        return caracteristicas
    
    def clasificador_emocion_sensible(self, caracteristicas: Dict, 
                                    contexto: str = 'general', 
                                    descripcion: str = "") -> Dict:
        """Clasificador optimizado para análisis temporal"""
        if not caracteristicas:
            return {'neutral': 1.0}
        
        sens = self.config_autista['sensibilidad_micro_gestos']
        puntuaciones = {}
        
        # Clasificar cada emoción
        puntuaciones['feliz'] = self._clasificar_felicidad(caracteristicas, sens)
        puntuaciones['triste'] = self._clasificar_tristeza(caracteristicas, sens)
        puntuaciones['enojado'] = self._clasificar_enojo(caracteristicas, sens)
        puntuaciones['sorpresa'] = self._clasificar_sorpresa(caracteristicas, sens)
        puntuaciones['miedo'] = self._clasificar_miedo(caracteristicas, sens)
        puntuaciones['disgusto'] = self._clasificar_disgusto(caracteristicas, sens)
        puntuaciones['neutral'] = self._clasificar_neutral(caracteristicas, sens)
        
        # Aplicar ajustes contextuales
        puntuaciones = self._aplicar_contexto(puntuaciones, contexto)
        
        # Normalizar puntuaciones
        return self._normalizar_puntuaciones(puntuaciones)
    
    def _clasificar_felicidad(self, caract: Dict, sens: float) -> float:
        """Clasifica la emoción de felicidad"""
        puntuacion = 0.0
        if caract.get('sonrisa_genuina', 0) > 0.5:
            puntuacion += 0.4 * sens
        if caract.get('elevacion_esquinas_boca', 0) > 0.03:
            puntuacion += 0.3 * sens
        if caract.get('apertura_ojos', 0.5) > 0.45 and caract.get('tension_periorbitaria', 0) < 0.15:
            puntuacion += 0.2 * sens
        if caract.get('brillo_promedio', 0.5) > 0.5:
            puntuacion += 0.1 * sens
        return min(1.0, puntuacion)
    
    def _clasificar_tristeza(self, caract: Dict, sens: float) -> float:
        """Clasifica la emoción de tristeza"""
        puntuacion = 0.0
        if caract.get('apertura_ojos', 0.5) < 0.35:
            puntuacion += 0.3 * sens
        if caract.get('elevacion_esquinas_boca', 0) < -0.02:
            puntuacion += 0.3 * sens
        if caract.get('intensidad_cejas', 0.5) < 0.4:
            puntuacion += 0.2 * sens
        if caract.get('brillo_promedio', 0.5) < 0.45:
            puntuacion += 0.2 * sens
        return min(1.0, puntuacion)
    
    def _clasificar_enojo(self, caract: Dict, sens: float) -> float:
        """Clasifica la emoción de enojo"""
        puntuacion = 0.0
        if caract.get('cejas_fruncidas', 0) > 0.5:
            puntuacion += 0.4 * sens
        if caract.get('tension_frente', 0) > 0.18:
            puntuacion += 0.3 * sens
        if caract.get('ojos_entrecerrados', 0) > 0.5:
            puntuacion += 0.2 * sens
        if caract.get('tension_labial', 0) > 0.16:
            puntuacion += 0.1 * sens
        return min(1.0, puntuacion)
    
    def _clasificar_sorpresa(self, caract: Dict, sens: float) -> float:
        """Clasifica la emoción de sorpresa"""
        puntuacion = 0.0
        if caract.get('ojos_muy_abiertos', 0) > 0.5:
            puntuacion += 0.4 * sens
        if caract.get('cejas_elevadas', 0) > 0.5:
            puntuacion += 0.3 * sens
        if caract.get('actividad_bucal', 0) > 0.15:
            puntuacion += 0.2 * sens
        if 0.45 < caract.get('brillo_promedio', 0.5) < 0.7:
            puntuacion += 0.1 * sens
        return min(1.0, puntuacion)
    
    def _clasificar_miedo(self, caract: Dict, sens: float) -> float:
        """Clasifica la emoción de miedo"""
        puntuacion = 0.0
        if caract.get('simetria_facial', 0.8) < 0.72:
            puntuacion += 0.3 * sens
        if 0.32 < caract.get('apertura_ojos', 0.5) < 0.55:
            puntuacion += 0.25 * sens
        if caract.get('tension_mejillas', 0) > 0.14:
            puntuacion += 0.25 * sens
        if caract.get('intensidad_expresion', 0) > 0.2:
            puntuacion += 0.2 * sens
        return min(1.0, puntuacion)
    
    def _clasificar_disgusto(self, caract: Dict, sens: float) -> float:
        """Clasifica la emoción de disgusto"""
        puntuacion = 0.0
        if caract.get('elevacion_esquinas_boca', 0) < -0.05:
            puntuacion += 0.35 * sens
        if caract.get('tension_labial', 0) > 0.18:
            puntuacion += 0.3 * sens
        if caract.get('cejas_fruncidas', 0) > 0.3:
            puntuacion += 0.2 * sens
        if caract.get('actividad_bucal', 0) > 0.18:
            puntuacion += 0.15 * sens
        return min(1.0, puntuacion)
    
    def _clasificar_neutral(self, caract: Dict, sens: float) -> float:
        """Clasifica la emoción neutral"""
        puntuacion = 0.0
        if 0.44 < caract.get('brillo_promedio', 0.5) < 0.58:
            puntuacion += 0.2 * sens
        if caract.get('simetria_facial', 0.8) > 0.78:
            puntuacion += 0.2 * sens
        if caract.get('tension_frente', 0) < 0.08:
            puntuacion += 0.2 * sens
        if abs(caract.get('elevacion_esquinas_boca', 0)) < 0.015:
            puntuacion += 0.2 * sens
        if 0.38 < caract.get('apertura_ojos', 0.5) < 0.62:
            puntuacion += 0.2 * sens
        return min(1.0, puntuacion)
    
    def _aplicar_contexto(self, puntuaciones: Dict, contexto: str) -> Dict:
        """Aplica ajustes contextuales a las puntuaciones"""
        if contexto in self.contextos_predefinidos:
            config = self.contextos_predefinidos[contexto]
            for key, valor in config.items():
                if key.startswith('sensibilidad_'):
                    emocion = key.replace('sensibilidad_', '')
                    if emocion in puntuaciones:
                        puntuaciones[emocion] *= valor
        return puntuaciones
    
    def _normalizar_puntuaciones(self, puntuaciones: Dict) -> Dict:
        """Normaliza las puntuaciones para que sumen 1"""
        suma_total = sum(puntuaciones.values())
        if suma_total > 0:
            for emocion in puntuaciones:
                puntuaciones[emocion] /= suma_total
        else:
            puntuaciones['neutral'] = 1.0
        return puntuaciones

# =============================================================================
# CLASE GENERADOR DE SUGERENCIAS CON IA
# =============================================================================

class GeneradorSugerenciasIA:
    """Generador de sugerencias personalizadas usando Gemini AI"""
    
    def __init__(self, api_key: str = None):
        """Inicializa el generador de sugerencias"""
        self.api_key = api_key or GEMINI_API_KEY
        self.model = None
        if self.api_key and GEMINI_AVAILABLE and self.api_key != "TU_API_KEY_AQUI":
            self._inicializar_gemini()
    
    def _inicializar_gemini(self):
        """Inicializa la conexión con Gemini AI"""
        try:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-pro')
            
            # Test de conexión silencioso
            test_response = self.model.generate_content(
                "OK",
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=10,
                )
            )
            
            if not test_response or not test_response.text:
                self.model = None
                
        except Exception as e:
            self.model = None
    
    def generar_sugerencias_personalizadas(self, reporte: Dict, metadata: Dict, 
                                         audio_analisis: Dict, tipo_usuario: str = "madre") -> Dict:
        """Genera sugerencias personalizadas basadas en el análisis completo"""
        
        if not self.model:
            return self._sugerencias_fallback(tipo_usuario)
        
        # Crear prompt contextualizado
        prompt = self._crear_prompt_analisis(reporte, metadata, audio_analisis, tipo_usuario)
        
        try:
            # Configurar safety settings para contenido terapéutico
            safety_settings = {
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            }
            
            response = self.model.generate_content(
                prompt,
                safety_settings=safety_settings,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    top_p=0.8,
                    max_output_tokens=2000,
                )
            )
            
            return self._procesar_respuesta_gemini(response.text)
            
        except Exception as e:
            return self._sugerencias_fallback(tipo_usuario)
    
    def _crear_prompt_analisis(self, reporte: Dict, metadata: Dict, 
                              audio_analisis: Dict, tipo_usuario: str) -> str:
        """Crea un prompt especializado para análisis de comunicación en autismo"""
        
        stats = reporte.get('estadisticas_generales', {})
        patrones = reporte.get('patrones_temporales', {})
        momentos = reporte.get('momentos_clave', {})
        
        # Extraer métricas clave
        felicidad_prom = stats.get('feliz', {}).get('promedio', 0)
        estres_prom = (
            stats.get('enojado', {}).get('promedio', 0) +
            stats.get('miedo', {}).get('promedio', 0) +
            stats.get('triste', {}).get('promedio', 0)
        )
        variabilidad = patrones.get('variabilidad_emocional', 0)
        estabilidad = patrones.get('estabilidad_temporal', 0)
        
        # Datos de audio
        transcripcion = audio_analisis.get('transcripcion', {})
        patrones_vocales = audio_analisis.get('patrones_vocales', {})
        
        contexto = metadata.get('contexto', 'general')
        duracion = metadata.get('duracion', 0)
        descripcion = metadata.get('descripcion', 'No especificada')
        
        # Determinar perfil del usuario
        user_context = {
            'madre': "madre de un niño con Trastorno del Espectro Autista",
            'teraputa': "terapeuta especializado en autismo",
            'educador': "educador de educación especial",
            'medico': "profesional médico especializado en desarrollo infantil"
        }.get(tipo_usuario, "cuidador de un niño con autismo")
        
        prompt = f"""
Como experto en Trastorno del Espectro Autista (TEA) y comunicación infantil, analiza los siguientes datos de una sesión audiovisual y proporciona recomendaciones específicas para una {user_context}.

DATOS DE LA SESIÓN:
- Contexto: {contexto.replace('_', ' ').title()}
- Duración: {duracion:.1f} segundos
- Descripción: {descripcion}

ANÁLISIS EMOCIONAL (VIDEO):
- Felicidad promedio: {felicidad_prom:.1%}
- Nivel de estrés: {estres_prom:.1%}
- Variabilidad emocional: {variabilidad:.2f}
- Estabilidad temporal: {estabilidad:.1%}
- Momento más feliz: {momentos.get('pico_felicidad', {}).get('timestamp', 0):.1f}s
- Momento más desafiante: {momentos.get('momento_mas_negativo', {}).get('timestamp', 0):.1f}s

ANÁLISIS DE COMUNICACIÓN (AUDIO):
- Texto detectado: "{transcripcion.get('texto_detectado', 'No detectado')}"
- Palabras identificadas: {len(transcripcion.get('palabras_identificadas', []))}
- Frases completas: {len(transcripcion.get('frases_completas', []))}
- Momentos de vocalización: {len(patrones_vocales.get('momentos_vocalizacion', []))}
- Patrones repetitivos detectados: {patrones_vocales.get('patrones_comunicacion', {}).get('nivel_repeticion', 0):.1%}
- Características prosódicas: {self._formatear_prosodia(patrones_vocales.get('caracteristicas_prosodicas', {}))}

TRANSICIONES EMOCIONALES:
{self._formatear_transiciones(patrones.get('transiciones_frecuentes', []))}

INSTRUCCIONES ESPECÍFICAS PARA {tipo_usuario.upper()}:
- Usa lenguaje comprensible y empático
- Incluye estrategias prácticas e implementables en casa/clínica
- Considera las necesidades únicas de comunicación en TEA
- Proporciona ejemplos específicos y concretos
- Mantén un enfoque positivo y esperanzador

Por favor proporciona:

1. INTERPRETACIÓN INTEGRAL (2-3 frases):
   - Análisis conjunto de emociones y comunicación
   - Identificación de fortalezas comunicativas
   - Áreas de oportunidad detectadas

2. ESTRATEGIAS DE COMUNICACIÓN (4-5 puntos específicos):
   - Técnicas para mejorar la expresión verbal/no verbal
   - Métodos para reducir frustración comunicativa
   - Herramientas de apoyo visual o tecnológico

3. RECOMENDACIONES EMOCIONALES (3-4 puntos):
   - Estrategias para momentos de alto estrés
   - Formas de potenciar momentos de felicidad
   - Técnicas de autorregulación

4. PLAN DE SEGUIMIENTO (2-3 puntos):
   - Objetivos a corto plazo (1-2 semanas)
   - Indicadores de progreso a observar
   - Cuándo buscar apoyo profesional adicional

5. RECURSOS Y ACTIVIDADES (3-4 sugerencias):
   - Actividades específicas para el hogar
   - Recursos educativos recomendados
   - Aplicaciones o herramientas útiles

IMPORTANTE: Adapta las recomendaciones al nivel de experiencia de una {user_context} y usa ejemplos prácticos.

Formato la respuesta en JSON:
{{
    "interpretacion_integral": "...",
    "estrategias_comunicacion": ["...", "...", "..."],
    "recomendaciones_emocionales": ["...", "..."],
    "plan_seguimiento": ["...", "..."],
    "recursos_actividades": ["...", "..."],
    "alertas_importantes": ["..."]
}}
"""
        
        return prompt
    
    def _formatear_prosodia(self, caracteristicas: Dict) -> str:
        """Formatea las características prosódicas para el prompt"""
        if not caracteristicas:
            return "No disponible"
        
        items = []
        if 'pitch_promedio' in caracteristicas:
            items.append(f"Tono: {caracteristicas['pitch_promedio']:.0f}Hz")
        if 'pitch_variabilidad' in caracteristicas:
            items.append(f"Variabilidad: {caracteristicas['pitch_variabilidad']:.1f}")
        if 'pitch_rango' in caracteristicas:
            items.append(f"Rango: {caracteristicas['pitch_rango']:.0f}Hz")
        
        return ", ".join(items) if items else "Análisis básico disponible"
    
    def _formatear_transiciones(self, transiciones: List) -> str:
        """Formatea las transiciones emocionales para el prompt"""
        if not transiciones:
            return "- No se detectaron transiciones significativas"
        
        formatted = []
        for trans in transiciones[:3]:  # Máximo 3 transiciones
            formatted.append(f"- {trans.get('desde', 'desconocido')} → {trans.get('hacia', 'desconocido')} "
                           f"({trans.get('frecuencia', 0)} veces)")
        
        return "\n".join(formatted)
    
    def _procesar_respuesta_gemini(self, respuesta: str) -> Dict:
        """Procesa la respuesta de Gemini y la convierte a diccionario"""
        try:
            # Intentar extraer JSON de la respuesta
            import re
            json_match = re.search(r'\{.*\}', respuesta, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                return json.loads(json_str)
            else:
                # Si no hay JSON, crear estructura básica
                return {
                    "interpretacion_integral": "Análisis completado exitosamente",
                    "estrategias_comunicacion": ["Revisar respuesta completa para estrategias detalladas"],
                    "recomendaciones_emocionales": ["Consultar texto completo para recomendaciones"],
                    "plan_seguimiento": ["Implementar sugerencias gradualmente"],
                    "recursos_actividades": ["Buscar recursos adicionales según necesidad"],
                    "alertas_importantes": [],
                    "respuesta_completa": respuesta
                }
        except Exception as e:
            return self._sugerencias_fallback("general")
    
    def _sugerencias_fallback(self, tipo_usuario: str) -> Dict:
        """Proporciona sugerencias básicas cuando no está disponible Gemini"""
        return {
            "interpretacion_integral": "Análisis completado sin IA avanzada. Se recomienda consultar con un profesional especializado en TEA para interpretación detallada.",
            "estrategias_comunicacion": [
                "Mantener rutinas de comunicación consistentes",
                "Usar apoyos visuales para facilitar la comprensión",
                "Practicar turnos en la conversación",
                "Celebrar todos los intentos de comunicación"
            ],
            "recomendaciones_emocionales": [
                "Identificar y respetar las necesidades sensoriales del niño",
                "Crear un ambiente predecible y estructurado",
                "Usar técnicas de autorregulación apropiadas para la edad"
            ],
            "plan_seguimiento": [
                "Observar patrones de comunicación diarios",
                "Registrar progresos en un diario",
                "Consultar con especialistas según necesidad"
            ],
            "recursos_actividades": [
                "Actividades sensoriales adaptadas",
                "Juegos de causa y efecto",
                "Rutinas de lectura con apoyo visual",
                "Aplicaciones educativas especializadas en TEA"
            ],
            "alertas_importantes": [
                "IA no disponible - se muestran sugerencias generales",
                "Consulte con profesionales para análisis personalizado"
            ]
        }

# =============================================================================
# CLASE PRINCIPAL - ANALIZADOR DE VIDEO
# =============================================================================

class AnalizadorVideo:
    """Clase principal que coordina el análisis completo de video y audio"""
    
    def __init__(self):
        """Inicializa el analizador de video"""
        self.detector = DetectorEmocionesMejorado()
        self.analizador_audio = AnalizadorAudio()
        self.generador_sugerencias = GeneradorSugerenciasIA()
    
    def procesar_video_completo(self, video_path: str, intervalo_frames: int = 20, 
                               contexto: str = 'general', descripcion: str = "") -> Dict:
        """Procesa un video completo y genera análisis integral"""
        
        try:
            # Abrir video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                st.error("❌ No se pudo abrir el video")
                return None
            
            # Obtener información del video
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duracion = total_frames / fps if fps > 0 else 0
            
            # Inicializar resultados
            resultados = {
                'metadata': {
                    'fps': fps,
                    'total_frames': total_frames,
                    'duracion': duracion,
                    'contexto': contexto,
                    'descripcion': descripcion
                },
                'frames_analizados': [],
                'emociones_temporales': [],
                'analisis_audio': {},
                'timestamp_analisis': datetime.now().isoformat()
            }
            
            # Procesar frames de video
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            frame_count = 0
            frames_procesados = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % intervalo_frames == 0:
                    timestamp = frame_count / fps if fps > 0 else frame_count
                    
                    # Actualizar progreso
                    progreso = frame_count / total_frames
                    progress_bar.progress(progreso)
                    status_text.text(f"🎥 Analizando video: {progreso:.1%} - Frame {frame_count}")
                    
                    # Procesar frame
                    resultado_frame = self._procesar_frame(frame, timestamp, contexto, descripcion)
                    if resultado_frame:
                        resultados['frames_analizados'].append(resultado_frame)
                        resultados['emociones_temporales'].append({
                            'timestamp': timestamp,
                            **resultado_frame['emociones']
                        })
                    
                    frames_procesados += 1
                
                frame_count += 1
            
            cap.release()
            
            # Procesar audio
            status_text.text("🎵 Analizando audio...")
            progress_bar.progress(0.8)
            
            audio_path = self.analizador_audio.extraer_audio_de_video(video_path)
            if audio_path:
                try:
                    # Análisis de patrones vocales
                    patrones_vocales = self.analizador_audio.analizar_patrones_vocales(audio_path)
                    
                    # Transcripción
                    transcripcion = self.analizador_audio.transcribir_audio(audio_path)
                    
                    resultados['analisis_audio'] = {
                        'patrones_vocales': patrones_vocales,
                        'transcripcion': transcripcion
                    }
                    
                    # Limpiar archivo de audio temporal
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
                        
                except Exception as e:
                    st.warning(f"⚠️ Error en análisis de audio: {e}")
            
            progress_bar.progress(1.0)
            status_text.text("✅ Análisis completado")
            
            return resultados
            
        except Exception as e:
            st.error(f"❌ Error en procesamiento: {e}")
            return None
    
    def _procesar_frame(self, frame: np.ndarray, timestamp: float, 
                       contexto: str, descripcion: str) -> Dict:
        """Procesa un frame individual"""
        try:
            # Detectar rostros
            rostros = self.detector.detectar_rostros(frame)
            
            if not rostros:
                return None
            
            # Procesar el rostro más grande (principal)
            rostro_principal = max(rostros, key=lambda r: r.size)
            
            # Extraer características
            caracteristicas = self.detector.extraer_caracteristicas_micro_gestos(rostro_principal)
            
            if not caracteristicas:
                return None
            
            # Clasificar emociones
            emociones = self.detector.clasificador_emocion_sensible(
                caracteristicas, contexto, descripcion
            )
            
            return {
                'timestamp': timestamp,
                'caracteristicas': caracteristicas,
                'emociones': emociones,
                'rostros_detectados': len(rostros)
            }
            
        except Exception as e:
            return None
    
    def generar_reporte_temporal(self, resultados: Dict) -> Dict:
        """Genera un reporte completo del análisis temporal"""
        if not resultados or not resultados['emociones_temporales']:
            return {}
        
        df = pd.DataFrame(resultados['emociones_temporales'])
        
        # Estadísticas generales
        estadisticas_generales = {}
        emociones = ['feliz', 'triste', 'enojado', 'sorpresa', 'miedo', 'disgusto', 'neutral']
        
        for emocion in emociones:
            if emocion in df.columns:
                estadisticas_generales[emocion] = {
                    'promedio': float(df[emocion].mean()),
                    'maximo': float(df[emocion].max()),
                    'minimo': float(df[emocion].min()),
                    'desviacion': float(df[emocion].std())
                }
        
        # Patrones temporales
        patrones_temporales = self._analizar_patrones_temporales(df)
        
        # Momentos clave
        momentos_clave = self._identificar_momentos_clave(df)
        
        # Transiciones emocionales
        transiciones = self._analizar_transiciones(df)
        
        reporte = {
            'estadisticas_generales': estadisticas_generales,
            'patrones_temporales': patrones_temporales,
            'momentos_clave': momentos_clave,
            'transiciones_emocionales': transiciones,
            'duracion_total': resultados['metadata']['duracion'],
            'frames_analizados': len(resultados['frames_analizados']),
            'timestamp_reporte': datetime.now().isoformat()
        }
        
        return reporte
    
    def _analizar_patrones_temporales(self, df: pd.DataFrame) -> Dict:
        """Analiza patrones temporales en las emociones"""
        patrones = {}
        
        try:
            # Variabilidad emocional global
            emociones_cols = [col for col in df.columns if col != 'timestamp']
            variabilidad = df[emociones_cols].std().mean()
            patrones['variabilidad_emocional'] = float(variabilidad)
            
            # Estabilidad temporal (correlación entre frames consecutivos)
            estabilidades = []
            for col in emociones_cols:
                if len(df[col]) > 1:
                    corr = df[col].corr(df[col].shift(1))
                    if not np.isnan(corr):
                        estabilidades.append(corr)
            
            patrones['estabilidad_temporal'] = float(np.mean(estabilidades)) if estabilidades else 0.0
            
            # Tendencias temporales
            tendencias = {}
            for col in emociones_cols:
                if len(df) > 2:
                    # Regresión lineal simple
                    x = np.arange(len(df))
                    y = df[col].values
                    pendiente = np.polyfit(x, y, 1)[0]
                    tendencias[col] = float(pendiente)
            
            patrones['tendencias'] = tendencias
            
        except Exception as e:
            st.warning(f"⚠️ Error en análisis de patrones temporales: {e}")
        
        return patrones
    
    def _identificar_momentos_clave(self, df: pd.DataFrame) -> Dict:
        """Identifica momentos clave en el análisis emocional"""
        momentos = {}
        
        try:
            # Pico de felicidad
            if 'feliz' in df.columns:
                idx_max_feliz = df['feliz'].idxmax()
                momentos['pico_felicidad'] = {
                    'timestamp': float(df.loc[idx_max_feliz, 'timestamp']),
                    'valor': float(df.loc[idx_max_feliz, 'feliz']),
                    'contexto': 'momento_mas_positivo'
                }
            
            # Momento más negativo
            cols_negativas = ['triste', 'enojado', 'miedo']
            df_neg = df[cols_negativas].fillna(0)
            df['negatividad_total'] = df_neg.sum(axis=1)
            
            if 'negatividad_total' in df.columns and df['negatividad_total'].max() > 0:
                idx_max_neg = df['negatividad_total'].idxmax()
                momentos['momento_mas_negativo'] = {
                    'timestamp': float(df.loc[idx_max_neg, 'timestamp']),
                    'valor': float(df.loc[idx_max_neg, 'negatividad_total']),
                    'contexto': 'momento_mas_desafiante'
                }
            
            # Momento más neutral/estable
            if 'neutral' in df.columns:
                idx_max_neutral = df['neutral'].idxmax()
                momentos['momento_mas_estable'] = {
                    'timestamp': float(df.loc[idx_max_neutral, 'timestamp']),
                    'valor': float(df.loc[idx_max_neutral, 'neutral']),
                    'contexto': 'momento_mas_calmado'
                }
            
        except Exception as e:
            st.warning(f"⚠️ Error identificando momentos clave: {e}")
        
        return momentos
    
    def _analizar_transiciones(self, df: pd.DataFrame) -> Dict:
        """Analiza las transiciones entre estados emocionales"""
        transiciones = {
            'transiciones_detectadas': [],
            'transiciones_frecuentes': [],
            'patron_dominante': None
        }
        
        try:
            emociones_cols = [col for col in df.columns if col != 'timestamp']
            
            # Identificar emoción dominante en cada frame
            df['emocion_dominante'] = df[emociones_cols].idxmax(axis=1)
            
            # Detectar cambios
            cambios = df['emocion_dominante'] != df['emocion_dominante'].shift(1)
            indices_cambio = df[cambios].index.tolist()
            
            # Analizar transiciones
            for i in range(1, len(indices_cambio)):
                idx_actual = indices_cambio[i]
                idx_anterior = indices_cambio[i-1]
                
                desde = df.loc[idx_anterior, 'emocion_dominante']
                hacia = df.loc[idx_actual, 'emocion_dominante']
                timestamp = df.loc[idx_actual, 'timestamp']
                
                transiciones['transiciones_detectadas'].append({
                    'desde': desde,
                    'hacia': hacia,
                    'timestamp': float(timestamp)
                })
            
            # Contar transiciones frecuentes
            conteo_transiciones = {}
            for trans in transiciones['transiciones_detectadas']:
                key = f"{trans['desde']}->{trans['hacia']}"
                conteo_transiciones[key] = conteo_transiciones.get(key, 0) + 1
            
            # Ordenar por frecuencia
            transiciones_ordenadas = sorted(
                conteo_transiciones.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            for trans_key, frecuencia in transiciones_ordenadas[:5]:  # Top 5
                desde, hacia = trans_key.split('->')
                transiciones['transiciones_frecuentes'].append({
                    'desde': desde,
                    'hacia': hacia,
                    'frecuencia': frecuencia
                })
            
            # Patrón dominante
            if transiciones['transiciones_frecuentes']:
                transiciones['patron_dominante'] = transiciones['transiciones_frecuentes'][0]
            
        except Exception as e:
            st.warning(f"⚠️ Error en análisis de transiciones: {e}")
        
        return transiciones

# =============================================================================
# INTERFAZ DE USUARIO STREAMLIT
# =============================================================================

def configurar_pagina():
    """Configura la página de Streamlit"""
    st.set_page_config(
        page_title="🧠 Análisis de Video TEA",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def sidebar_configuracion():
    """Crea la barra lateral con configuraciones"""
    st.sidebar.header("⚙️ Configuración del Análisis")
    
    # Tipo de usuario
    tipo_usuario = st.sidebar.selectbox(
        "👤 Tipo de Usuario",
        options=['madre', 'terapeuta', 'educador', 'medico'],
        help="Selecciona tu perfil para sugerencias personalizadas",
        format_func=lambda x: {
            'madre': '👩 Madre/Padre',
            'terapeuta': '🩺 Terapeuta',
            'educador': '👨‍🏫 Educador',
            'medico': '⚕️ Médico'
        }[x]
    )
    
    st.sidebar.subheader("📍 Contexto de la Sesión")
    
    contexto = st.sidebar.selectbox(
        "Situación del Video",
        options=[
            'actividad_casa',
            'momento_alimentacion',
            'juego_libre',
            'actividad_estructurada',
            'interaccion_social',
            'terapia_individual',
            'evaluacion_diagnostica'
        ],
        help="Selecciona el contexto para optimizar el análisis",
        format_func=lambda x: {
            'actividad_casa': '🏠 Actividad en Casa',
            'momento_alimentacion': '🍽️ Momento de Alimentación',
            'juego_libre': '🎮 Juego Libre',
            'actividad_estructurada': '📚 Actividad Estructurada',
            'interaccion_social': '👥 Interacción Social',
            'terapia_individual': '🩺 Terapia Individual',
            'evaluacion_diagnostica': '🔬 Evaluación Diagnóstica'
        }[x]
    )
    
    # Descripción detallada
    descripcion = st.sidebar.text_area(
        "Descripción de la Situación",
        placeholder="Ej: Mi hijo jugando con sus juguetes favoritos en la sala...",
        help="Describe qué está pasando en el video para un análisis más preciso"
    )
    
    # Parámetros técnicos
    st.sidebar.subheader("🔧 Configuración Técnica")
    
    intervalo_frames = st.sidebar.slider(
        "Intervalo de Análisis (frames)",
        min_value=10,
        max_value=60,
        value=20,
        help="Cada cuántos frames analizar (menor = más detallado pero más lento)"
    )
    
    sensibilidad = st.sidebar.slider(
        "Sensibilidad de Detección",
        min_value=0.8,
        max_value=2.0,
        value=1.4,
        step=0.1,
        help="Ajusta la sensibilidad para expresiones sutiles (recomendado: 1.4 para TEA)"
    )
    
    return tipo_usuario, contexto, descripcion, intervalo_frames, sensibilidad

def tab_subir_video(tipo_usuario, contexto, descripcion, intervalo_frames, sensibilidad):
    """Pestaña para subir y procesar video"""
    st.header("📹 Cargar Video para Análisis")
    
    # Información sobre el proceso
    with st.expander("ℹ️ ¿Cómo funciona esta herramienta?"):
        st.markdown("""
        **Esta herramienta analiza dos aspectos clave:**
        
        🎭 **Análisis Emocional (Video):**
        - Detecta expresiones faciales y micro-gestos
        - Identifica patrones emocionales a lo largo del tiempo
        - Analiza momentos de felicidad, estrés, calma, etc.
        
        🎵 **Análisis Comunicativo (Audio):**
        - Transcribe palabras y frases cuando es posible
        - Analiza patrones de vocalización
        - Detecta intentos de comunicación
        - Identifica patrones repetitivos (ecolalia)
        
        **El proceso toma aproximadamente:**
        - Videos de 30s: 1-2 minutos
        - Videos de 1-2 min: 3-5 minutos
        - Videos más largos: proporcional
        """)
    
    # Uploader de video
    uploaded_video = st.file_uploader(
        "Selecciona el video de tu hijo/a",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Formatos soportados: MP4, AVI, MOV, MKV (máximo recomendado: 5 minutos)"
    )
    
    if uploaded_video is not None:
        # Guardar video temporal
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_video.read())
            temp_video_path = tmp_file.name
        
        # Mostrar información del video
        st.success(f"✅ Video cargado: {uploaded_video.name}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"📁 **Archivo**: {uploaded_video.name}")
            st.info(f"📏 **Tamaño**: {uploaded_video.size / (1024*1024):.1f} MB")
        
        with col2:
            st.info(f"👤 **Analizando para**: {tipo_usuario.title()}")
            st.info(f"📍 **Contexto**: {contexto.replace('_', ' ').title()}")
        
        # Botón para iniciar análisis
        if st.button("🚀 Comenzar Análisis Completo", type="primary", use_container_width=True):
            st.info("🔄 Iniciando análisis completo (video + audio)...")
            
            # Crear analizador
            analizador = AnalizadorVideo()
            analizador.detector.config_autista['sensibilidad_micro_gestos'] = sensibilidad
            
            # Procesar video completo
            with st.spinner("⚙️ Analizando emociones y comunicación..."):
                resultados = analizador.procesar_video_completo(
                    temp_video_path, 
                    intervalo_frames, 
                    contexto, 
                    descripcion
                )
            
            if resultados:
                # Guardar en session_state
                st.session_state['resultados_completos'] = resultados
                st.session_state['analizador'] = analizador
                st.session_state['configuracion'] = {
                    'tipo_usuario': tipo_usuario,
                    'contexto': contexto,
                    'descripcion': descripcion,
                    'sensibilidad': sensibilidad
                }
                
                st.success("✅ ¡Análisis completo finalizado!")
                
                # Mostrar resumen rápido
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Duración", f"{resultados['metadata']['duracion']:.1f}s")
                with col2:
                    st.metric("Frames Analizados", len(resultados['frames_analizados']))
                with col3:
                    audio_info = resultados.get('analisis_audio', {})
                    vocalizaciones = len(audio_info.get('patrones_vocales', {}).get('momentos_vocalizacion', []))
                    st.metric("Vocalizaciones", vocalizaciones)
                with col4:
                    transcripcion = audio_info.get('transcripcion', {})
                    palabras = len(transcripcion.get('palabras_identificadas', []))
                    st.metric("Palabras Detectadas", palabras)
                
                st.info("👆 **Ve a las otras pestañas para ver los resultados detallados**")
            
            # Limpiar archivo temporal
            try:
                os.remove(temp_video_path)
            except:
                pass
    
    else:
        st.markdown("""
        ### 📝 Consejos para mejores resultados:
        
        **Video ideal:**
        - 📱 Duración: 30 segundos a 3 minutos
        - 🎥 El rostro del niño debe ser visible la mayor parte del tiempo
        - 💡 Buena iluminación (luz natural preferible)
        - 🔇 Audio claro (sin mucho ruido de fondo)
        
        **Situaciones recomendadas:**
        - 🎮 Momentos de juego
        - 🍽️ Durante comidas
        - 📚 Actividades de aprendizaje
        - 👥 Interacciones sociales
        - 🏠 Rutinas diarias
        """)

def tab_analisis_visual():
    """Pestaña para análisis visual de emociones"""
    st.header("📊 Análisis Visual de Emociones")
    
    if 'resultados_completos' in st.session_state:
        resultados = st.session_state['resultados_completos']
        
        if resultados['emociones_temporales']:
            df = pd.DataFrame(resultados['emociones_temporales'])
            
            # Gráfico temporal de emociones
            st.subheader("📈 Evolución Emocional en el Tiempo")
            
            emociones = ['feliz', 'triste', 'enojado', 'sorpresa', 'miedo', 'disgusto', 'neutral']
            colores = ['#22c55e', '#3b82f6', '#ef4444', '#f59e0b', '#8b5cf6', '#06b6d4', '#6b7280']
            
            fig_temporal = go.Figure()
            
            for emocion, color in zip(emociones, colores):
                if emocion in df.columns:
                    fig_temporal.add_trace(go.Scatter(
                        x=df['timestamp'],
                        y=df[emocion],
                        mode='lines+markers',
                        name=emocion.capitalize(),
                        line=dict(color=color, width=3),
                        marker=dict(size=5),
                        hovertemplate=f"<b>{emocion.capitalize()}</b><br>" +
                                    "Tiempo: %{x:.1f}s<br>" +
                                    "Intensidad: %{y:.1%}<extra></extra>"
                    ))
            
            fig_temporal.update_layout(
                title="Cómo se sintió tu hijo/a durante el video",
                xaxis_title="Tiempo (segundos)",
                yaxis_title="Intensidad Emocional",
                height=500,
                hovermode='x unified',
                yaxis=dict(tickformat='.0%', range=[0, 1]),
                font=dict(size=12)
            )
            
            st.plotly_chart(fig_temporal, use_container_width=True)
            
            # Estadísticas resumidas
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("😊 Momentos Felices")
                felicidad_prom = df['feliz'].mean() if 'feliz' in df.columns else 0
                if felicidad_prom > 0.4:
                    st.success(f"¡Excelente! {felicidad_prom:.1%} del tiempo")
                    st.write("Tu hijo/a mostró muchos momentos de felicidad")
                elif felicidad_prom > 0.2:
                    st.info(f"Bueno: {felicidad_prom:.1%} del tiempo")
                    st.write("Se observan momentos positivos")
                else:
                    st.warning(f"Limitado: {felicidad_prom:.1%} del tiempo")
                    st.write("Pocos momentos de felicidad detectados")
            
            with col2:
                st.subheader("😰 Momentos Desafiantes")
                estres = (df.get('enojado', 0) + df.get('miedo', 0) + df.get('triste', 0)).mean()
                if estres < 0.2:
                    st.success(f"Bajo: {estres:.1%} del tiempo")
                    st.write("Tu hijo/a se mantuvo calmado")
                elif estres < 0.4:
                    st.warning(f"Moderado: {estres:.1%} del tiempo")
                    st.write("Algunos momentos de estrés")
                else:
                    st.error(f"Alto: {estres:.1%} del tiempo")
                    st.write("Varios momentos desafiantes observados")
            
            with col3:
                st.subheader("⚖️ Estabilidad")
                variabilidad = df[emociones].std().mean()
                if variabilidad < 0.15:
                    st.success("Alta estabilidad emocional")
                    st.write("Emociones consistentes")
                elif variabilidad < 0.25:
                    st.info("Estabilidad moderada")
                    st.write("Algunos cambios emocionales")
                else:
                    st.warning("Variabilidad alta")
                    st.write("Cambios emocionales frecuentes")
            
            # Gráfico de distribución
            st.subheader("🥧 Distribución Emocional General")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Pie chart
                promedios = {emocion: df[emocion].mean() for emocion in emociones if emocion in df.columns}
                
                fig_pie = px.pie(
                    values=list(promedios.values()),
                    names=list(promedios.keys()),
                    title="¿Cómo se sintió la mayor parte del tiempo?",
                    color_discrete_sequence=colores
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                # Métricas clave
                st.subheader("📊 Métricas Clave")
                
                # Momento más feliz
                if 'feliz' in df.columns:
                    idx_max_feliz = df['feliz'].idxmax()
                    momento_feliz = df.loc[idx_max_feliz]
                    st.metric(
                        "😊 Pico de Felicidad",
                        f"{momento_feliz['timestamp']:.1f}s",
                        f"{momento_feliz['feliz']:.1%}"
                    )
                
                # Momento más desafiante
                df['estres_total'] = df.get('enojado', 0) + df.get('miedo', 0) + df.get('triste', 0)
                idx_max_estres = df['estres_total'].idxmax()
                momento_estres = df.loc[idx_max_estres]
                st.metric(
                    "😔 Momento Desafiante",
                    f"{momento_estres['timestamp']:.1f}s",
                    f"{momento_estres['estres_total']:.1%}"
                )
        
        else:
            st.warning("⚠️ No se detectaron datos emocionales para visualizar")
    
    else:
        st.info("👆 Primero sube y analiza un video en la pestaña 'Subir Video'")

def tab_analisis_audio():
    """Pestaña para análisis de audio"""
    st.header("🎵 Análisis de Comunicación y Audio")
    
    if 'resultados_completos' in st.session_state:
        resultados = st.session_state['resultados_completos']
        audio_data = resultados.get('analisis_audio', {})
        
        if audio_data:
            transcripcion = audio_data.get('transcripcion', {})
            patrones_vocales = audio_data.get('patrones_vocales', {})
            
            # Transcripción
            st.subheader("🗣️ ¿Qué dijo tu hijo/a?")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                texto_detectado = transcripcion.get('texto_detectado', '')
                confianza = transcripcion.get('confianza', 0)
                
                if texto_detectado and texto_detectado not in ['[Vocalización sin palabras claras detectadas]', '[Error en transcripción]']:
                    st.success(f"**Texto detectado**: \"{texto_detectado}\"")
                    st.info(f"**Confianza**: {confianza:.1%}")
                    
                    palabras = transcripcion.get('palabras_identificadas', [])
                    if palabras:
                        st.write(f"**Palabras identificadas**: {', '.join(palabras)}")
                    
                    frases = transcripcion.get('frases_completas', [])
                    if frases:
                        st.write(f"**Frases completas**: {len(frases)}")
                else:
                    st.info("**Comunicación no verbal detectada**")
                    st.write("Tu hijo/a se comunicó principalmente a través de gestos y expresiones faciales")
            
            with col2:
                palabras_count = len(transcripcion.get('palabras_identificadas', []))
                frases_count = len(transcripcion.get('frases_completas', []))
                
                st.metric("Palabras", palabras_count)
                st.metric("Frases", frases_count)
                
                if palabras_count > 0:
                    st.success("¡Comunicación verbal!")
                else:
                    st.info("Comunicación no verbal")
            
            # Patrones vocales
            st.subheader("🎵 Patrones de Vocalización")
            
            if patrones_vocales:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    duracion_total = patrones_vocales.get('duracion_total', 0)
                    st.metric("Duración Total", f"{duracion_total:.1f}s")
                    
                    energia = patrones_vocales.get('energia_promedio', 0)
                    st.metric("Energía Vocal", f"{energia:.3f}")
                
                with col2:
                    vocalizaciones = patrones_vocales.get('momentos_vocalizacion', [])
                    st.metric("Vocalizaciones", len(vocalizaciones))
                    
                    if vocalizaciones:
                        duracion_prom = np.mean([v['duracion'] for v in vocalizaciones])
                        st.metric("Duración Promedio", f"{duracion_prom:.1f}s")
                
                with col3:
                    patrones_rep = patrones_vocales.get('patrones_comunicacion', {})
                    nivel_rep = patrones_rep.get('nivel_repeticion', 0)
                    st.metric("Patrones Repetitivos", f"{nivel_rep:.1%}")
                    
                    if nivel_rep > 0.3:
                        st.warning("Ecolalia detectada")
                    else:
                        st.success("Comunicación variada")
                
                # Gráfico de momentos de vocalización
                if vocalizaciones:
                    st.subheader("📊 Momentos de Comunicación")
                    
                    # Crear DataFrame para el gráfico
                    vocal_data = []
                    for i, v in enumerate(vocalizaciones):
                        vocal_data.append({
                            'inicio': v['inicio'],
                            'fin': v['fin'],
                            'duracion': v['duracion'],
                            'numero': i + 1
                        })
                    
                    df_vocal = pd.DataFrame(vocal_data)
                    
                    fig_vocal = go.Figure()
                    
                    for _, row in df_vocal.iterrows():
                        fig_vocal.add_trace(go.Scatter(
                            x=[row['inicio'], row['fin']],
                            y=[row['numero'], row['numero']],
                            mode='lines',
                            line=dict(width=8, color='#8b5cf6'),
                            name=f"Vocalización {row['numero']}",
                            hovertemplate=f"<b>Vocalización {row['numero']}</b><br>" +
                                        f"Inicio: {row['inicio']:.1f}s<br>" +
                                        f"Fin: {row['fin']:.1f}s<br>" +
                                        f"Duración: {row['duracion']:.1f}s<extra></extra>"
                        ))
                    
                    fig_vocal.update_layout(
                        title="Línea de Tiempo de Vocalizaciones",
                        xaxis_title="Tiempo (segundos)",
                        yaxis_title="Número de Vocalización",
                        height=400,
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig_vocal, use_container_width=True)
            
            # Características prosódicas
            caracteristicas_pros = patrones_vocales.get('caracteristicas_prosodicas', {})
            if caracteristicas_pros:
                st.subheader("🎼 Características de la Voz")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    pitch_prom = caracteristicas_pros.get('pitch_promedio', 0)
                    if pitch_prom > 0:
                        st.metric("Tono Promedio", f"{pitch_prom:.0f} Hz")
                        
                        if pitch_prom > 250:
                            st.info("Tono agudo (típico en niños)")
                        elif pitch_prom > 150:
                            st.info("Tono medio")
                        else:
                            st.info("Tono grave")
                
                with col2:
                    pitch_var = caracteristicas_pros.get('pitch_variabilidad', 0)
                    if pitch_var > 0:
                        st.metric("Variabilidad Tonal", f"{pitch_var:.1f}")
                        
                        if pitch_var > 50:
                            st.success("Entonación expresiva")
                        elif pitch_var > 25:
                            st.info("Entonación moderada")
                        else:
                            st.warning("Entonación plana")
                
                with col3:
                    pitch_rango = caracteristicas_pros.get('pitch_rango', 0)
                    if pitch_rango > 0:
                        st.metric("Rango Tonal", f"{pitch_rango:.0f} Hz")
                        
                        if pitch_rango > 100:
                            st.success("Amplio rango vocal")
                        else:
                            st.info("Rango vocal limitado")
        
        else:
            st.warning("⚠️ No se pudo analizar el audio del video")
    
    else:
        st.info("👆 Primero sube y analiza un video en la pestaña 'Subir Video'")

def tab_reporte_completo():
    """Pestaña para el reporte completo"""
    st.header("📋 Reporte Completo de Análisis")
    
    if 'resultados_completos' in st.session_state and 'analizador' in st.session_state:
        resultados = st.session_state['resultados_completos']
        analizador = st.session_state['analizador']
        config = st.session_state.get('configuracion', {})
        
        # Generar reporte
        reporte = analizador.generar_reporte_temporal(resultados)
        
        if reporte:
            # Header del reporte
            st.subheader("ℹ️ Información de la Sesión")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Fecha de análisis**: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
                st.write(f"**Contexto**: {config.get('contexto', '').replace('_', ' ').title()}")
                st.write(f"**Duración del video**: {resultados['metadata']['duracion']:.1f} segundos")
            
            with col2:
                st.write(f"**Analizado para**: {config.get('tipo_usuario', '').title()}")
                st.write(f"**Frames analizados**: {len(resultados['frames_analizados'])}")
                st.write(f"**Sensibilidad utilizada**: {config.get('sensibilidad', 1.0)}")
            
            if config.get('descripcion'):
                st.write(f"**Descripción**: {config.get('descripcion')}")
            
            st.divider()
            
            # Resumen ejecutivo
            st.subheader("📊 Resumen Ejecutivo")
            
            stats = reporte['estadisticas_generales']
            audio_data = resultados.get('analisis_audio', {})
            
            # Métricas principales
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                felicidad = stats.get('feliz', {}).get('promedio', 0)
                st.metric("😊 Felicidad", f"{felicidad:.1%}")
                if felicidad > 0.5:
                    st.success("Excelente")
                elif felicidad > 0.3:
                    st.info("Bueno")
                else:
                    st.warning("A mejorar")
            
            with col2:
                estres = (
                    stats.get('enojado', {}).get('promedio', 0) +
                    stats.get('miedo', {}).get('promedio', 0) +
                    stats.get('triste', {}).get('promedio', 0)
                )
                st.metric("😰 Estrés", f"{estres:.1%}")
                if estres < 0.2:
                    st.success("Bajo")
                elif estres < 0.4:
                    st.warning("Moderado")
                else:
                    st.error("Alto")
            
            with col3:
                transcripcion = audio_data.get('transcripcion', {})
                palabras = len(transcripcion.get('palabras_identificadas', []))
                st.metric("🗣️ Palabras", palabras)
                if palabras > 5:
                    st.success("Comunicativo")
                elif palabras > 0:
                    st.info("Algo comunicativo")
                else:
                    st.info("No verbal")
            
            with col4:
                patrones_vocales = audio_data.get('patrones_vocales', {})
                vocalizaciones = len(patrones_vocales.get('momentos_vocalizacion', []))
                st.metric("🎵 Vocalizaciones", vocalizaciones)
                if vocalizaciones > 3:
                    st.success("Activo")
                elif vocalizaciones > 0:
                    st.info("Moderado")
                else:
                    st.warning("Silencioso")
            
            # Análisis detallado
            st.subheader("🔍 Análisis Detallado")
            
            # Patrones emocionales
            with st.expander("📈 Patrones Emocionales", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Estadísticas por Emoción:**")
                    for emocion in ['feliz', 'triste', 'enojado', 'miedo', 'sorpresa', 'disgusto', 'neutral']:
                        if emocion in stats:
                            prom = stats[emocion]['promedio']
                            max_val = stats[emocion]['maximo']
                            st.write(f"• **{emocion.capitalize()}**: {prom:.1%} promedio (máx: {max_val:.1%})")
                
                with col2:
                    st.write("**Momentos Clave:**")
                    momentos = reporte['momentos_clave']
                    
                    if 'pico_felicidad' in momentos:
                        pico_feliz = momentos['pico_felicidad']
                        st.success(f"😊 **Momento más feliz**: {pico_feliz['timestamp']:.1f}s ({pico_feliz['valor']:.1%})")
                    
                    if 'momento_mas_negativo' in momentos:
                        momento_neg = momentos['momento_mas_negativo']
                        st.warning(f"😔 **Momento desafiante**: {momento_neg['timestamp']:.1f}s")
                    
                    if 'momento_mas_estable' in momentos:
                        momento_estable = momentos['momento_mas_estable']
                        st.info(f"😌 **Momento más calmado**: {momento_estable['timestamp']:.1f}s")
    
    else:
        st.info("👆 Primero sube y analiza un video en la pestaña 'Subir Video'")

def tab_sugerencias_personalizadas():
    """Pestaña para sugerencias personalizadas con IA"""
    st.header("💡 Sugerencias Personalizadas")
    
    if 'resultados_completos' in st.session_state and 'analizador' in st.session_state:
        resultados = st.session_state['resultados_completos']
        analizador = st.session_state['analizador']
        config = st.session_state.get('configuracion', {})
        
        # Generar reporte para las sugerencias
        reporte = analizador.generar_reporte_temporal(resultados)
        audio_data = resultados.get('analisis_audio', {})
        
        if st.button("🤖 Generar Sugerencias con IA", type="primary", use_container_width=True):
            with st.spinner("🧠 Analizando resultados y generando sugerencias personalizadas..."):
                sugerencias = analizador.generador_sugerencias.generar_sugerencias_personalizadas(
                    reporte=reporte,
                    metadata=resultados['metadata'],
                    audio_analisis=audio_data,
                    tipo_usuario=config.get('tipo_usuario', 'madre')
                )
            
            if sugerencias:
                # Mostrar interpretación integral
                st.subheader("🎯 Interpretación del Análisis")
                st.write(sugerencias.get('interpretacion_integral', ''))
                
                # Estrategias de comunicación
                st.subheader("🗣️ Estrategias de Comunicación")
                estrategias = sugerencias.get('estrategias_comunicacion', [])
                for i, estrategia in enumerate(estrategias, 1):
                    st.write(f"**{i}.** {estrategia}")
                
                # Recomendaciones emocionales
                st.subheader("❤️ Recomendaciones Emocionales")
                recomendaciones = sugerencias.get('recomendaciones_emocionales', [])
                for i, recomendacion in enumerate(recomendaciones, 1):
                    st.write(f"**{i}.** {recomendacion}")
                
                # Plan de seguimiento
                st.subheader("📅 Plan de Seguimiento")
                plan = sugerencias.get('plan_seguimiento', [])
                for i, item in enumerate(plan, 1):
                    st.write(f"**{i}.** {item}")
                
                # Recursos y actividades
                st.subheader("🎮 Recursos y Actividades Sugeridas")
                recursos = sugerencias.get('recursos_actividades', [])
                for i, recurso in enumerate(recursos, 1):
                    st.write(f"**{i}.** {recurso}")
                
                # Alertas importantes
                alertas = sugerencias.get('alertas_importantes', [])
                if alertas:
                    st.subheader("⚠️ Información Importante")
                    for alerta in alertas:
                        st.warning(alerta)
                
                # Respuesta completa si está disponible
                if 'respuesta_completa' in sugerencias:
                    with st.expander("📄 Respuesta Completa de la IA"):
                        st.write(sugerencias['respuesta_completa'])
        
        else:
            # Mostrar información básica mientras tanto
            st.info("Haz clic en el botón para generar sugerencias personalizadas basadas en tu análisis.")
            
            # Mostrar resumen básico
            st.subheader("📊 Resumen del Análisis")
            
            if reporte:
                stats = reporte.get('estadisticas_generales', {})
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Emociones Detectadas:**")
                    for emocion in ['feliz', 'neutral', 'triste', 'enojado']:
                        if emocion in stats:
                            prom = stats[emocion]['promedio']
                            st.write(f"• {emocion.capitalize()}: {prom:.1%}")
                
                with col2:
                    st.write("**Comunicación:**")
                    transcripcion = audio_data.get('transcripcion', {})
                    patrones_vocales = audio_data.get('patrones_vocales', {})
                    
                    palabras = len(transcripcion.get('palabras_identificadas', []))
                    vocalizaciones = len(patrones_vocales.get('momentos_vocalizacion', []))
                    
                    st.write(f"• Palabras detectadas: {palabras}")
                    st.write(f"• Vocalizaciones: {vocalizaciones}")
                    st.write(f"• Duración total: {resultados['metadata']['duracion']:.1f}s")
    
    else:
        st.info("👆 Primero sube y analiza un video en la pestaña 'Subir Video'")

# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal de la aplicación"""
    # Configurar página
    configurar_pagina()
    
    # Título principal
    st.markdown('<h1 class="main-header">🧠 Análisis de Video para Niños con TEA</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <p style="font-size: 1.2rem; color: #666;">
            Herramienta especializada para el análisis de emociones y comunicación en niños con Trastorno del Espectro Autista
        </p>
        <p style="color: #888;">
            🎥 Análisis de Video + 🎵 Análisis de Audio + 🤖 Sugerencias con IA
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Configuración de la barra lateral
    tipo_usuario, contexto, descripcion, intervalo_frames, sensibilidad = sidebar_configuracion()
    
    # Crear pestañas principales
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎥 Subir Video", 
        "📊 Análisis Visual", 
        "🎵 Análisis de Audio", 
        "📋 Reporte Completo", 
        "💡 Sugerencias Personalizadas"
    ])
    
    # Ejecutar cada pestaña
    with tab1:
        tab_subir_video(tipo_usuario, contexto, descripcion, intervalo_frames, sensibilidad)
    
    with tab2:
        tab_analisis_visual()
    
    with tab3:
        tab_analisis_audio()
    
    with tab4:
        tab_reporte_completo()
    
    with tab5:
        tab_sugerencias_personalizadas()
    
    # Footer con información adicional
    st.markdown("---")
    
    with st.expander("ℹ️ Información Técnica y Limitaciones"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **🔬 Tecnología Utilizada:**
            - OpenCV para procesamiento de video
            - Librosa para análisis de audio
            - Speech Recognition para transcripción
            - Gemini AI para sugerencias personalizadas
            - Análisis de micro-gestos faciales
            - Detección de patrones prosódicos
            """)
        
        with col2:
            st.markdown("""
            **⚠️ Limitaciones Importantes:**
            - Esta herramienta es de apoyo, no diagnóstica
            - Requiere videos con rostro visible
            - La transcripción puede fallar con audio ruidoso
            - Las sugerencias de IA son orientativas
            - Siempre consulte con profesionales especializados
            - No reemplaza la evaluación clínica profesional
            """)
    
    st.markdown("""
    <div style="text-align: center; margin-top: 2rem; padding: 1rem; background-color: #f0f2f6; border-radius: 10px;">
        <p style="color: #666; margin: 0;">
            💙 Desarrollado con amor para apoyar a familias y profesionales en el cuidado de niños con TEA
        </p>
        <p style="color: #888; margin: 0; font-size: 0.9rem;">
            Recuerda: cada niño es único y especial. Esta herramienta complementa, no reemplaza, el cuidado profesional.
        </p>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# UTILIDADES ADICIONALES
# =============================================================================

def limpiar_archivos_temporales():
    """Limpia archivos temporales creados durante el análisis"""
    try:
        import glob
        temp_files = glob.glob("/tmp/*_audio.wav") + glob.glob("/tmp/tmp*.mp4")
        for file in temp_files:
            try:
                os.remove(file)
            except:
                pass
    except:
        pass

def validar_video(video_file) -> Tuple[bool, str]:
    """Valida que el archivo de video sea procesable"""
    try:
        # Validar tamaño (máximo 100MB)
        if video_file.size > 100 * 1024 * 1024:
            return False, "El archivo es demasiado grande (máximo 100MB)"
        
        # Validar extensión
        valid_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        if not any(video_file.name.lower().endswith(ext) for ext in valid_extensions):
            return False, "Formato de video no soportado"
        
        return True, "Video válido"
        
    except Exception as e:
        return False, f"Error validando video: {str(e)}"

def formatear_duracion(segundos: float) -> str:
    """Formatea la duración en un formato legible"""
    if segundos < 60:
        return f"{segundos:.1f}s"
    elif segundos < 3600:
        minutos = int(segundos // 60)
        secs = segundos % 60
        return f"{minutos}m {secs:.0f}s"
    else:
        horas = int(segundos // 3600)
        minutos = int((segundos % 3600) // 60)
        return f"{horas}h {minutos}m"

def exportar_reporte_json(resultados: Dict, reporte: Dict) -> str:
    """Exporta el reporte completo en formato JSON"""
    try:
        export_data = {
            'metadata': resultados.get('metadata', {}),
            'reporte_estadisticas': reporte,
            'timestamp_exportacion': datetime.now().isoformat(),
            'version_herramienta': "1.0.0",
            'nota': "Análisis realizado con herramienta de apoyo TEA - No es un diagnóstico médico"
        }
        
        return json.dumps(export_data, indent=2, ensure_ascii=False)
        
    except Exception as e:
        st.error(f"Error exportando reporte: {e}")
        return ""

def mostrar_consejos_optimizacion():
    """Muestra consejos para optimizar el análisis"""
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
# CONFIGURACIÓN PARA EJECUCIÓN
# =============================================================================

if __name__ == "__main__":
    # Limpiar archivos temporales al inicio
    limpiar_archivos_temporales()
    
    try:
        # Ejecutar aplicación principal
        main()
        
        # Mostrar consejos adicionales
        mostrar_consejos_optimizacion()
        
    except Exception as e:
        st.error(f"❌ Error en la aplicación: {e}")
        st.info("🔄 Intenta recargar la página o contacta al soporte técnico")
    
    finally:
        # Limpiar archivos temporales al final
        limpiar_archivos_temporales()

# =============================================================================
# CONFIGURACIÓN DE STREAMLIT PARA DESPLIEGUE
# =============================================================================

"""
Para ejecutar esta aplicación:

1. Instalar dependencias:
   pip install streamlit opencv-python numpy pandas plotly librosa speechrecognition moviepy google-generativeai pillow matplotlib seaborn

2. Ejecutar la aplicación:
   streamlit run app.py

3. Configurar variables de entorno (opcional):
   export GEMINI_API_KEY="tu_api_key_aqui"

4. Para despliegue en producción:
   - Configurar secrets.toml en .streamlit/
   - Usar st.secrets["GEMINI_API_KEY"] en lugar de la constante
   - Optimizar para recursos limitados del servidor
"""