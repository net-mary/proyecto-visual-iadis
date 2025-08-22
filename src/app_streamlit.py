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
import requests
import os

# Intentar importar Google Generative AI con manejo de errores
try:
    import google.generativeai as genai
    from google.generativeai.types import HarmCategory, HarmBlockThreshold
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    st.warning("⚠️ Google Generative AI no está instalado. Ejecuta: pip install google-generativeai")

class DetectorEmocionesMejorado:
    """Detector de emociones optimizado para análisis de video"""
    def __init__(self):
        self.config_autista = {
            'sensibilidad_micro_gestos': 1.3,
            'umbral_confusion_reducido': 0.15,
            'peso_contexto': 0.25,
            'calibracion_sutil': True
        }
        
        self.contextos_predefinidos = {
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
            }
        }
        
        # Configurar detector de rostros
        self.face_cascade = None
        self._init_face_detection()
    
    def _init_face_detection(self):
        """Inicializa el detector de rostros"""
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except:
            st.warning("⚠️ Detector de rostros no disponible. Usando análisis de imagen completa.")
    
    def detectar_rostros(self, frame):
        """Detecta rostros en un frame"""
        if self.face_cascade is None:
            return [frame]  # Retorna frame completo si no hay detector
        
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
        
        caracteristicas = {}
        
        try:
            # Características globales
            caracteristicas['brillo_promedio'] = np.mean(rostro_norm)
            caracteristicas['contraste_global'] = np.std(rostro_norm)
            caracteristicas['intensidad_expresion'] = np.std(rostro_norm)
            
            # Análisis por regiones (simulado para demo)
            region_cejas = rostro_norm[:28, 16:96]
            region_ojos = rostro_norm[25:55, 20:92]
            region_boca = rostro_norm[70:105, 25:87]
            
            # Características de cejas
            caracteristicas['intensidad_cejas'] = np.mean(region_cejas)
            caracteristicas['variacion_cejas'] = np.std(region_cejas)
            caracteristicas['cejas_fruncidas'] = 1.0 if np.std(region_cejas) > 0.12 else 0.0
            caracteristicas['cejas_elevadas'] = 1.0 if np.mean(region_cejas) > 0.55 else 0.0
            
            # Características de ojos
            caracteristicas['apertura_ojos'] = np.mean(region_ojos)
            caracteristicas['tension_periorbitaria'] = np.std(region_ojos)
            caracteristicas['ojos_entrecerrados'] = 1.0 if np.mean(region_ojos) < 0.38 else 0.0
            caracteristicas['ojos_muy_abiertos'] = 1.0 if np.mean(region_ojos) > 0.62 else 0.0
            
            # Características de boca
            caracteristicas['actividad_bucal'] = np.std(region_boca)
            caracteristicas['elevacion_esquinas_boca'] = (np.mean(region_boca[:, :15]) + np.mean(region_boca[:, -15:])) / 2 - np.mean(region_boca[:, 30:32])
            caracteristicas['tension_labial'] = np.std(region_boca)
            caracteristicas['sonrisa_genuina'] = 1.0 if caracteristicas['elevacion_esquinas_boca'] > 0.04 else 0.0
            
            # Gradientes para tensión muscular
            grad_x = cv2.Sobel(rostro, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(rostro, cv2.CV_64F, 0, 1, ksize=3)
            
            caracteristicas['tension_frente'] = np.std(grad_y[:30, :]) / 255.0
            caracteristicas['tension_mejillas'] = np.std(grad_x[40:80, :]) / 255.0
            
            # Simetría facial
            mitad_izq = rostro_norm[:, :56]
            mitad_der = np.fliplr(rostro_norm[:, 56:])
            caracteristicas['simetria_facial'] = 1.0 - np.mean(np.abs(mitad_izq - mitad_der))
            
        except Exception as e:
            st.error(f"Error en extracción de características: {e}")
            return {}
        
        return caracteristicas
    
    def clasificador_emocion_sensible(self, caracteristicas: Dict, 
                                    contexto: str = 'general', 
                                    descripcion: str = "") -> Dict:
        """Clasificador optimizado para análisis temporal"""
        if not caracteristicas:
            return {'neutral': 1.0}
        
        puntuaciones = {}
        sens = self.config_autista['sensibilidad_micro_gestos']
        
        # FELIZ - Análisis detallado
        puntuacion_feliz = 0.0
        if caracteristicas.get('sonrisa_genuina', 0) > 0.5:
            puntuacion_feliz += 0.4 * sens
        if caracteristicas.get('elevacion_esquinas_boca', 0) > 0.03:
            puntuacion_feliz += 0.3 * sens
        if caracteristicas.get('apertura_ojos', 0.5) > 0.45 and caracteristicas.get('tension_periorbitaria', 0) < 0.15:
            puntuacion_feliz += 0.2 * sens
        if caracteristicas.get('brillo_promedio', 0.5) > 0.5:
            puntuacion_feliz += 0.1 * sens
        puntuaciones['feliz'] = min(1.0, puntuacion_feliz)
        
        # TRISTE - Detección sutil
        puntuacion_triste = 0.0
        if caracteristicas.get('apertura_ojos', 0.5) < 0.35:
            puntuacion_triste += 0.3 * sens
        if caracteristicas.get('elevacion_esquinas_boca', 0) < -0.02:
            puntuacion_triste += 0.3 * sens
        if caracteristicas.get('intensidad_cejas', 0.5) < 0.4:
            puntuacion_triste += 0.2 * sens
        if caracteristicas.get('brillo_promedio', 0.5) < 0.45:
            puntuacion_triste += 0.2 * sens
        puntuaciones['triste'] = min(1.0, puntuacion_triste)
        
        # ENOJADO - Tensión muscular
        puntuacion_enojado = 0.0
        if caracteristicas.get('cejas_fruncidas', 0) > 0.5:
            puntuacion_enojado += 0.4 * sens
        if caracteristicas.get('tension_frente', 0) > 0.18:
            puntuacion_enojado += 0.3 * sens
        if caracteristicas.get('ojos_entrecerrados', 0) > 0.5:
            puntuacion_enojado += 0.2 * sens
        if caracteristicas.get('tension_labial', 0) > 0.16:
            puntuacion_enojado += 0.1 * sens
        puntuaciones['enojado'] = min(1.0, puntuacion_enojado)
        
        # SORPRESA
        puntuacion_sorpresa = 0.0
        if caracteristicas.get('ojos_muy_abiertos', 0) > 0.5:
            puntuacion_sorpresa += 0.4 * sens
        if caracteristicas.get('cejas_elevadas', 0) > 0.5:
            puntuacion_sorpresa += 0.3 * sens
        if caracteristicas.get('actividad_bucal', 0) > 0.15:
            puntuacion_sorpresa += 0.2 * sens
        if 0.45 < caracteristicas.get('brillo_promedio', 0.5) < 0.7:
            puntuacion_sorpresa += 0.1 * sens
        puntuaciones['sorpresa'] = min(1.0, puntuacion_sorpresa)
        
        # MIEDO - Combinación sutil
        puntuacion_miedo = 0.0
        if caracteristicas.get('simetria_facial', 0.8) < 0.72:
            puntuacion_miedo += 0.3 * sens
        if 0.32 < caracteristicas.get('apertura_ojos', 0.5) < 0.55:
            puntuacion_miedo += 0.25 * sens
        if caracteristicas.get('tension_mejillas', 0) > 0.14:
            puntuacion_miedo += 0.25 * sens
        if caracteristicas.get('intensidad_expresion', 0) > 0.2:
            puntuacion_miedo += 0.2 * sens
        puntuaciones['miedo'] = min(1.0, puntuacion_miedo)
        
        # DISGUSTO
        puntuacion_disgusto = 0.0
        if caracteristicas.get('elevacion_esquinas_boca', 0) < -0.05:
            puntuacion_disgusto += 0.35 * sens
        if caracteristicas.get('tension_labial', 0) > 0.18:
            puntuacion_disgusto += 0.3 * sens
        if caracteristicas.get('cejas_fruncidas', 0) > 0.3:
            puntuacion_disgusto += 0.2 * sens
        if caracteristicas.get('actividad_bucal', 0) > 0.18:
            puntuacion_disgusto += 0.15 * sens
        puntuaciones['disgusto'] = min(1.0, puntuacion_disgusto)
        
        # NEUTRAL - Balance
        puntuacion_neutral = 0.0
        if 0.44 < caracteristicas.get('brillo_promedio', 0.5) < 0.58:
            puntuacion_neutral += 0.2 * sens
        if caracteristicas.get('simetria_facial', 0.8) > 0.78:
            puntuacion_neutral += 0.2 * sens
        if caracteristicas.get('tension_frente', 0) < 0.08:
            puntuacion_neutral += 0.2 * sens
        if abs(caracteristicas.get('elevacion_esquinas_boca', 0)) < 0.015:
            puntuacion_neutral += 0.2 * sens
        if 0.38 < caracteristicas.get('apertura_ojos', 0.5) < 0.62:
            puntuacion_neutral += 0.2 * sens
        puntuaciones['neutral'] = min(1.0, puntuacion_neutral)
        
        # Aplicar ajustes contextuales
        if contexto in self.contextos_predefinidos:
            config = self.contextos_predefinidos[contexto]
            for key, valor in config.items():
                if key.startswith('sensibilidad_'):
                    emocion = key.replace('sensibilidad_', '')
                    if emocion in puntuaciones:
                        puntuaciones[emocion] *= valor
        
        # Normalización
        suma_total = sum(puntuaciones.values())
        if suma_total > 0:
            for emocion in puntuaciones:
                puntuaciones[emocion] /= suma_total
        else:
            puntuaciones['neutral'] = 1.0
        
        return puntuaciones

class GeneradorSugerenciasIA:
    """Generador de sugerencias personalizadas usando Gemini AI"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.model = None
        if api_key and GEMINI_AVAILABLE:
            self._inicializar_gemini()
    
    def _inicializar_gemini(self):
        """Inicializa la conexión con Gemini AI"""
        try:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-pro')
            
            # Test de conexión
            test_response = self.model.generate_content(
                "Responde 'OK' si recibes este mensaje",
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=10,
                )
            )
            
            if test_response and test_response.text:
                st.success("✅ Conexión con Gemini AI establecida")
            else:
                st.error("❌ Error: La API Key no parece funcionar")
                self.model = None
                
        except Exception as e:
            error_msg = str(e).lower()
            if "api_key" in error_msg or "authentication" in error_msg:
                st.error("❌ Error de autenticación: Verifica tu API Key")
            elif "quota" in error_msg or "limit" in error_msg:
                st.error("❌ Has excedido el límite de uso de la API")
            else:
                st.error(f"❌ Error al conectar con Gemini AI: {e}")
            self.model = None
    
    def generar_sugerencias_personalizadas(self, reporte: Dict, metadata: Dict, 
                                         tipo_usuario: str = "terapeuta") -> Dict:
        """Genera sugerencias personalizadas basadas en el análisis emocional"""
        
        if not self.model:
            return self._sugerencias_fallback()
        
        # Crear prompt contextualizado
        prompt = self._crear_prompt_analisis(reporte, metadata, tipo_usuario)
        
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
                    temperature=0.3,  # Más conservador para recomendaciones clínicas
                    top_p=0.8,
                    max_output_tokens=2000,
                )
            )
            
            return self._procesar_respuesta_gemini(response.text)
            
        except Exception as e:
            st.warning(f"⚠️ Error al generar sugerencias con IA: {e}")
            return self._sugerencias_fallback()
    
    def _crear_prompt_analisis(self, reporte: Dict, metadata: Dict, tipo_usuario: str) -> str:
        """Crea un prompt especializado para análisis de terapia autismo"""
        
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
        
        contexto = metadata.get('contexto', 'general')
        duracion = metadata.get('duracion', 0)
        descripcion = metadata.get('descripcion', 'No especificada')
        
        # Determinar perfil del usuario
        user_context = {
            'terapeuta': "profesional de la salud especializado en terapia para niños con autismo",
            'padre': "padre/madre de un niño con autismo",
            'educador': "educador especializado en necesidades especiales"
        }.get(tipo_usuario, "profesional trabajando con niños con autismo")
        
        prompt = f"""
Como experto en terapia para niños con Trastorno del Espectro Autista (TEA), analiza los siguientes datos de una sesión de video y proporciona recomendaciones específicas y prácticas para un {user_context}.

DATOS DE LA SESIÓN:
- Contexto: {contexto.replace('_', ' ').title()}
- Duración: {duracion:.1f} segundos
- Descripción de actividad: {descripcion}

ANÁLISIS EMOCIONAL:
- Felicidad promedio: {felicidad_prom:.1%}
- Nivel de estrés: {estres_prom:.1%}
- Variabilidad emocional: {variabilidad:.2f}
- Estabilidad temporal: {estabilidad:.1%}
- Momento más feliz: {momentos.get('pico_felicidad', {}).get('timestamp', 0):.1f}s
- Momento más desafiante: {momentos.get('momento_mas_negativo', {}).get('timestamp', 0):.1f}s

TRANSICIONES EMOCIONALES FRECUENTES:
{self._formatear_transiciones(patrones.get('transiciones_frecuentes', []))}

Por favor proporciona:

1. ANÁLISIS CLÍNICO (2-3 frases):
   - Interpretación de los patrones emocionales observados
   - Identificación de fortalezas y áreas de mejora

2. RECOMENDACIONES INMEDIATAS (3-4 puntos específicos):
   - Estrategias para la próxima sesión
   - Técnicas específicas basadas en los datos observados
   - Modificaciones ambientales o metodológicas sugeridas

3. ESTRATEGIAS A LARGO PLAZO (2-3 puntos):
   - Objetivos terapéuticos basados en los hallazgos
   - Plan de seguimiento y monitoreo

4. RECOMENDACIONES PARA EL ENTORNO (2-3 puntos):
   - Sugerencias para el hogar/escuela
   - Técnicas de generalización

5. SEÑALES DE ALERTA (si aplican):
   - Patrones que requieren atención especial
   - Cuándo buscar apoyo adicional

IMPORTANTE: 
- Usa lenguaje profesional pero accesible
- Incluye técnicas basadas en evidencia (ABA, TEACCH, etc.)
- Considera la edad típica de niños con TEA (2-12 años)
- Enfócate en estrategias prácticas e implementables
- Mantén un tono esperanzador y constructivo

Formato la respuesta en JSON con las siguientes secciones:
{{
    "analisis_clinico": "...",
    "recomendaciones_inmediatas": ["...", "...", "..."],
    "estrategias_largo_plazo": ["...", "..."],
    "recomendaciones_entorno": ["...", "..."],
    "señales_alerta": ["..."],
    "recursos_adicionales": ["..."]
}}
"""
        return prompt
    
    def _formatear_transiciones(self, transiciones: List) -> str:
        """Formatea las transiciones emocionales para el prompt"""
        if not transiciones:
            return "No se detectaron transiciones significativas"
        
        texto = ""
        for transicion, frecuencia in transiciones[:3]:  # Solo las 3 más frecuentes
            texto += f"- {transicion}: {frecuencia} veces\n"
        
        return texto
    
    def _procesar_respuesta_gemini(self, respuesta: str) -> Dict:
        """Procesa la respuesta de Gemini y la convierte a formato estructurado"""
        try:
            # Intentar extraer JSON de la respuesta
            inicio_json = respuesta.find('{')
            fin_json = respuesta.rfind('}') + 1
            
            if inicio_json != -1 and fin_json != 0:
                json_str = respuesta[inicio_json:fin_json]
                return json.loads(json_str)
            else:
                # Si no hay JSON, crear estructura básica
                return self._parsear_respuesta_texto(respuesta)
                
        except Exception as e:
            st.warning(f"⚠️ Error procesando respuesta de IA: {e}")
            return self._sugerencias_fallback()
    
    def _parsear_respuesta_texto(self, respuesta: str) -> Dict:
        """Parsea respuesta en texto libre a estructura organizada"""
        lineas = respuesta.split('\n')
        
        sugerencias = {
            'analisis_clinico': "",
            'recomendaciones_inmediatas': [],
            'estrategias_largo_plazo': [],
            'recomendaciones_entorno': [],
            'señales_alerta': [],
            'recursos_adicionales': []
        }
        
        seccion_actual = 'analisis_clinico'
        
        for linea in lineas:
            linea = linea.strip()
            if not linea:
                continue
                
            # Detectar cambios de sección
            if 'análisis' in linea.lower() or 'interpretación' in linea.lower():
                seccion_actual = 'analisis_clinico'
            elif 'inmediata' in linea.lower() or 'próxima' in linea.lower():
                seccion_actual = 'recomendaciones_inmediatas'
            elif 'largo plazo' in linea.lower() or 'seguimiento' in linea.lower():
                seccion_actual = 'estrategias_largo_plazo'
            elif 'entorno' in linea.lower() or 'hogar' in linea.lower():
                seccion_actual = 'recomendaciones_entorno'
            elif 'alerta' in linea.lower() or 'atención' in linea.lower():
                seccion_actual = 'señales_alerta'
            elif 'recurso' in linea.lower():
                seccion_actual = 'recursos_adicionales'
            
            # Agregar contenido a la sección actual
            if linea.startswith('-') or linea.startswith('*') or linea.startswith('•'):
                contenido = linea[1:].strip()
                if seccion_actual in ['recomendaciones_inmediatas', 'estrategias_largo_plazo', 
                                     'recomendaciones_entorno', 'señales_alerta', 'recursos_adicionales']:
                    sugerencias[seccion_actual].append(contenido)
            elif seccion_actual == 'analisis_clinico' and len(linea) > 20:
                sugerencias[seccion_actual] += linea + " "
        
        return sugerencias
    
    def _sugerencias_fallback(self) -> Dict:
        """Sugerencias básicas cuando la IA no está disponible"""
        return {
            'analisis_clinico': "Se requiere análisis manual de los patrones emocionales observados en el video.",
            'recomendaciones_inmediatas': [
                "Revisar los momentos de mayor estrés identificados en el análisis",
                "Implementar pausas sensoriales durante actividades desafiantes",
                "Reforzar positivamente los momentos de felicidad observados"
            ],
            'estrategias_largo_plazo': [
                "Establecer un sistema de monitoreo emocional regular",
                "Desarrollar estrategias de autorregulación personalizadas"
            ],
            'recomendaciones_entorno': [
                "Crear un ambiente predecible y estructurado",
                "Usar apoyos visuales para facilitar transiciones"
            ],
            'señales_alerta': [
                "Consultar con especialista si los patrones de estrés persisten"
            ],
            'recursos_adicionales': [
                "Considerar evaluación adicional si es necesario"
            ]
        }

class AnalizadorVideo:
    """Clase principal para análisis de videos"""
    
    def __init__(self):
        self.detector = DetectorEmocionesMejorado()
        self.generador_sugerencias = None
        
    def procesar_video(self, video_path: str, intervalo_frames: int = 30, 
                      contexto: str = 'general', descripcion: str = "") -> Dict:
        """Procesa un video completo y extrae emociones por fotograma"""
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            st.error("❌ Error: No se pudo abrir el video")
            return {}
        
        # Información del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duracion = total_frames / fps
        
        st.info(f"📹 **Video Info**: {total_frames} frames, {fps} FPS, {duracion:.1f}s duración")
        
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
            'rostros_detectados': [],
            'caracteristicas_temporales': []
        }
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        frame_count = 0
        frames_procesados = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Procesar cada N frames
            if frame_count % intervalo_frames == 0:
                timestamp = frame_count / fps
                
                status_text.text(f"⚙️ Procesando frame {frame_count}/{total_frames} (t={timestamp:.1f}s)")
                
                # Detectar rostros
                rostros = self.detector.detectar_rostros(frame)
                
                emociones_frame = []
                caracteristicas_frame = []
                
                for i, rostro in enumerate(rostros):
                    # Extraer características
                    caracteristicas = self.detector.extraer_caracteristicas_micro_gestos(rostro)
                    
                    # Clasificar emociones
                    emociones = self.detector.clasificador_emocion_sensible(
                        caracteristicas, contexto, descripcion
                    )
                    
                    emociones_frame.append(emociones)
                    caracteristicas_frame.append(caracteristicas)
                
                # Guardar resultados
                resultados['frames_analizados'].append({
                    'frame_number': frame_count,
                    'timestamp': timestamp,
                    'rostros_count': len(rostros)
                })
                
                # Crear el diccionario de emociones temporales correctamente
                emociones_temp = {
                    'timestamp': timestamp,
                    'frame_number': frame_count,
                }
                
                # Agregar emociones si existen
                if emociones_frame:
                    emociones_temp.update(emociones_frame[0])
                
                resultados['emociones_temporales'].append(emociones_temp)
                
                # Crear el diccionario de características temporales correctamente
                caracteristicas_temp = {
                    'timestamp': timestamp,
                    'frame_number': frame_count,
                }
                
                # Agregar características si existen
                if caracteristicas_frame:
                    caracteristicas_temp.update(caracteristicas_frame[0])
                
                resultados['caracteristicas_temporales'].append(caracteristicas_temp)
                
                frames_procesados += 1
                progress_bar.progress(frame_count / total_frames)
            
            frame_count += 1
        
        cap.release()
        progress_bar.progress(1.0)
        status_text.text(f"✅ Procesamiento completado: {frames_procesados} frames analizados")
        
        return resultados
    
    def generar_reporte_temporal(self, resultados: Dict) -> Dict:
        """Genera reporte de análisis temporal"""
        if not resultados.get('emociones_temporales'):
            return {}
        
        df = pd.DataFrame(resultados['emociones_temporales'])
        
        reporte = {
            'estadisticas_generales': {},
            'patrones_temporales': {},
            'momentos_clave': {},
            'recomendaciones': []
        }
        
        # Estadísticas generales
        emociones = ['feliz', 'triste', 'enojado', 'sorpresa', 'miedo', 'disgusto', 'neutral']
        for emocion in emociones:
            if emocion in df.columns:
                reporte['estadisticas_generales'][emocion] = {
                    'promedio': df[emocion].mean(),
                    'maximo': df[emocion].max(),
                    'desviacion': df[emocion].std(),
                    'tiempo_dominante': (df[emocion] == df[emociones].max(axis=1)).sum() / len(df)
                }
        
        # Patrones temporales
        reporte['patrones_temporales'] = {
            'variabilidad_emocional': df[emociones].std().mean(),
            'estabilidad_temporal': 1 - df[emociones].diff().abs().mean().mean(),
            'transiciones_frecuentes': self._detectar_transiciones(df[emociones])
        }
        
        # Momentos clave
        reporte['momentos_clave'] = {
            'pico_felicidad': {
                'timestamp': df.loc[df['feliz'].idxmax(), 'timestamp'] if 'feliz' in df.columns else 0,
                'valor': df['feliz'].max() if 'feliz' in df.columns else 0
            },
            'momento_mas_negativo': {
                'timestamp': df.loc[(df['triste'] + df['enojado'] + df['miedo']).idxmax(), 'timestamp'],
                'valor': (df['triste'] + df['enojado'] + df['miedo']).max()
            }
        }
        
        # Generar recomendaciones
        reporte['recomendaciones'] = self._generar_recomendaciones(reporte, resultados['metadata'])
        
        return reporte
    
    def configurar_ia_sugerencias(self, api_key: str):
        """Configura el generador de sugerencias con IA"""
        self.generador_sugerencias = GeneradorSugerenciasIA(api_key)
    
    def generar_sugerencias_ia(self, reporte: Dict, metadata: Dict, 
                              tipo_usuario: str = "terapeuta") -> Dict:
        """Genera sugerencias personalizadas usando IA"""
        if self.generador_sugerencias:
            return self.generador_sugerencias.generar_sugerencias_personalizadas(
                reporte, metadata, tipo_usuario
            )
        else:
            st.warning("⚠️ Generador de sugerencias IA no configurado")
            return {}
    
    def _detectar_transiciones(self, df_emociones):
        """Detecta transiciones emocionales frecuentes"""
        transiciones = []
        for i in range(1, len(df_emociones)):
            emocion_actual = df_emociones.iloc[i].idxmax()
            emocion_anterior = df_emociones.iloc[i-1].idxmax()
            if emocion_actual != emocion_anterior:
                transiciones.append(f"{emocion_anterior} → {emocion_actual}")
        
        from collections import Counter
        return Counter(transiciones).most_common(5)
    
    def _generar_recomendaciones(self, reporte, metadata):
        """Genera recomendaciones basadas en el análisis"""
        recomendaciones = []
        contexto = metadata.get('contexto', 'general')
        
        # Análisis de felicidad
        felicidad_promedio = reporte['estadisticas_generales'].get('feliz', {}).get('promedio', 0)
        if felicidad_promedio > 0.6:
            recomendaciones.append({
                'tipo': 'positivo',
                'mensaje': f"✅ Excelente engagement emocional (felicidad {felicidad_promedio:.1%})",
                'accion': "Mantener este tipo de actividades"
            })
        elif felicidad_promedio < 0.2:
            recomendaciones.append({
                'tipo': 'atencion',
                'mensaje': f"⚠️ Bajo nivel de felicidad ({felicidad_promedio:.1%})",
                'accion': "Considerar ajustar la actividad o el enfoque terapéutico"
            })
        
        # Análisis de estrés
        estres_total = (
            reporte['estadisticas_generales'].get('enojado', {}).get('promedio', 0) +
            reporte['estadisticas_generales'].get('miedo', {}).get('promedio', 0) +
            reporte['estadisticas_generales'].get('triste', {}).get('promedio', 0)
        )
        
        if estres_total > 0.4:
            recomendaciones.append({
                'tipo': 'critico',
                'mensaje': f"🚨 Alto nivel de estrés detectado ({estres_total:.1%})",
                'accion': "Implementar técnicas de regulación emocional"
            })
        
        # Análisis de variabilidad
        variabilidad = reporte['patrones_temporales']['variabilidad_emocional']
        if variabilidad > 0.3:
            recomendaciones.append({
                'tipo': 'observacion',
                'mensaje': f"📊 Alta variabilidad emocional detectada",
                'accion': "Monitorear patrones y buscar factores desencadenantes"
            })
        
        # Recomendaciones específicas por contexto
        if contexto == 'terapia_individual':
            if felicidad_promedio < 0.3:
                recomendaciones.append({
                    'tipo': 'terapeutica',
                    'mensaje': "💡 Considerar ajustar enfoque terapéutico",
                    'accion': "Incorporar más elementos lúdicos o reducir demandas"
                })
        
        return recomendaciones

def configurar_gemini_api():
    """Configuración mejorada para la API de Gemini"""
    st.sidebar.subheader("🤖 Sugerencias con IA")
    
    if not GEMINI_AVAILABLE:
        st.sidebar.error("❌ Google Generative AI no instalado")
        st.sidebar.code("pip install google-generativeai")
        return None
    
    # Verificar si hay API key en variables de entorno
    api_key_env = os.getenv('GEMINI_API_KEY')
    
    if api_key_env:
        st.sidebar.success("✅ API Key encontrada en variables de entorno")
        return api_key_env
    
    # Input para la API key
    api_key = st.sidebar.text_input(
        "API Key de Gemini",
        type="password",
        help="Introduce tu API key de Google Gemini para sugerencias personalizadas",
        placeholder="AIza..."
    )
    
    # Instrucciones para obtener la API key
    with st.sidebar.expander("❓ ¿Cómo obtener la API Key?"):
        st.markdown("""
        **Pasos para obtener tu API Key de Gemini:**
        
        1. 🌐 Ve a [Google AI Studio](https://makersuite.google.com/app/apikey)
        2. 🔑 Inicia sesión con tu cuenta de Google
        3. 📋 Crea una nueva API Key
        4. 📋 Copia la key y pégala arriba
        
        **Formato esperado**: AIza...
        """)
    
    # Validación básica de la API key
    if api_key:
        if api_key.startswith('AIza') and len(api_key) > 30:
            st.sidebar.success("✅ Formato de API Key válido")
            return api_key
        else:
            st.sidebar.error("❌ Formato de API Key inválido. Debe empezar con 'AIza' y ser más larga.")
            return None
    
    return None

def formatear_sugerencias_texto(sugerencias: Dict, tipo_usuario: str, contexto: str) -> str:
    """Formatea las sugerencias para exportación en texto plano"""
    
    texto = f"""
SUGERENCIAS PERSONALIZADAS PARA {tipo_usuario.upper()}
Contexto: {contexto.replace('_', ' ').title()}
Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M')}

{'='*60}

ANÁLISIS CLÍNICO:
{sugerencias.get('analisis_clinico', 'No disponible')}

{'='*60}

RECOMENDACIONES INMEDIATAS:
"""
    
    for i, rec in enumerate(sugerencias.get('recomendaciones_inmediatas', []), 1):
        texto += f"{i}. {rec}\n"
    
    texto += f"""
{'='*60}

ESTRATEGIAS A LARGO PLAZO:
"""
    
    for i, estrategia in enumerate(sugerencias.get('estrategias_largo_plazo', []), 1):
        texto += f"{i}. {estrategia}\n"
    
    texto += f"""
{'='*60}

RECOMENDACIONES PARA EL ENTORNO:
"""
    
    for i, rec in enumerate(sugerencias.get('recomendaciones_entorno', []), 1):
        texto += f"{i}. {rec}\n"
    
    if sugerencias.get('señales_alerta'):
        texto += f"""
{'='*60}

SEÑALES DE ALERTA:
"""
        for i, alerta in enumerate(sugerencias.get('señales_alerta', []), 1):
            texto += f"{i}. {alerta}\n"
    
    if sugerencias.get('recursos_adicionales'):
        texto += f"""
{'='*60}

RECURSOS ADICIONALES:
"""
        for i, recurso in enumerate(sugerencias.get('recursos_adicionales', []), 1):
            texto += f"{i}. {recurso}\n"
    
    return texto

def configurar_pagina():
    """Configuración inicial de Streamlit"""
    st.set_page_config(
        page_title="🎬 Analizador de Emociones en Video",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.markdown("""
    <style>
    .main > div {
        padding-top: 1rem;
    }
    .stAlert {
        margin: 0.5rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc, #e2e8f0);
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3b82f6;
        margin: 0.5rem 0;
    }
    .recommendation-positive { background-color: #f0f9ff; border-left: 4px solid #10b981; }
    .recommendation-warning { background-color: #fffbeb; border-left: 4px solid #f59e0b; }
    .recommendation-critical { background-color: #fef2f2; border-left: 4px solid #ef4444; }
    </style>
    """, unsafe_allow_html=True)

def main():
    """Función principal de la aplicación"""
    configurar_pagina()
    
    # Título principal
    st.title("🎬 Analizador de Emociones en Video")
    st.markdown("*Análisis temporal de emociones con extracción de fotogramas y detección de rostros*")
    
    # Sidebar con configuración
    st.sidebar.header("⚙️ Configuración de Análisis")
    
    # Configuración de API de Gemini
    gemini_api_key = configurar_gemini_api()
    
    tipo_usuario = st.sidebar.selectbox(
        "Tipo de Usuario",
        options=['terapeuta', 'padre', 'educador'],
        help="Selecciona tu rol para personalizar las recomendaciones"
    )
    
    # Configuración de contexto
    contexto = st.sidebar.selectbox(
        "Contexto Clínico",
        options=[
            'terapia_individual',
            'evaluacion_diagnostica', 
            'juego_libre',
            'actividad_estructurada',
            'interaccion_social'
        ],
        help="Selecciona el contexto para optimizar el análisis"
    )
    
    # Descripción detallada
    descripcion = st.sidebar.text_area(
        "Descripción de la Actividad",
        placeholder="Ej: Sesión de terapia ABA con actividades de imitación...",
        help="Describe la actividad para contextualizar mejor el análisis"
    )
    
    # Parámetros técnicos
    st.sidebar.subheader("🔧 Parámetros Técnicos")
    
    intervalo_frames = st.sidebar.slider(
        "Intervalo de Análisis (frames)",
        min_value=10,
        max_value=60,
        value=30,
        help="Cada cuántos frames analizar (30 = cada segundo a 30fps)"
    )
    
    sensibilidad = st.sidebar.slider(
        "Sensibilidad de Detección",
        min_value=0.5,
        max_value=2.0,
        value=1.3,
        step=0.1,
        help="Ajusta la sensibilidad para expresiones sutiles"
    )
    
    # Tabs principales
    tab1, tab2, tab3, tab4 = st.tabs(["🎥 Análisis de Video", "📊 Visualización", "📋 Reporte Clínico", "🤖 Sugerencias IA"])
    
    with tab1:
        st.header("📹 Cargar y Procesar Video")
        
        # Uploader de video
        uploaded_video = st.file_uploader(
            "Selecciona un archivo de video",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Formatos soportados: MP4, AVI, MOV, MKV"
        )
        
        if uploaded_video is not None:
            # Guardar video temporal
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_video.read())
                temp_video_path = tmp_file.name
            
            # Mostrar información del video
            st.success(f"✅ Video cargado: {uploaded_video.name}")
            
            # Botón para iniciar análisis
            if st.button("🚀 Iniciar Análisis", type="primary"):
                st.info("🔄 Iniciando análisis del video...")
                
                # Crear analizador
                analizador = AnalizadorVideo()
                analizador.detector.config_autista['sensibilidad_micro_gestos'] = sensibilidad
                
                # Configurar IA si hay API key
                if gemini_api_key:
                    analizador.configurar_ia_sugerencias(gemini_api_key)
                
                # Procesar video
                resultados = analizador.procesar_video(
                    temp_video_path, 
                    intervalo_frames, 
                    contexto, 
                    descripcion
                )
                
                if resultados:
                    # Guardar en session_state
                    st.session_state['resultados_video'] = resultados
                    st.session_state['analizador'] = analizador
                    
                    st.success("✅ ¡Análisis completado!")
                    
                    # Mostrar resumen rápido
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Duración", f"{resultados['metadata']['duracion']:.1f}s")
                    with col2:
                        st.metric("Frames Totales", f"{resultados['metadata']['total_frames']}")
                    with col3:
                        st.metric("Frames Analizados", len(resultados['frames_analizados']))
                    with col4:
                        st.metric("FPS", f"{resultados['metadata']['fps']}")
        
        else:
            st.info("👆 Carga un video para comenzar el análisis")
    
    with tab2:
        st.header("📊 Visualización de Resultados")
        
        if 'resultados_video' in st.session_state:
            resultados = st.session_state['resultados_video']
            
            if resultados['emociones_temporales']:
                df = pd.DataFrame(resultados['emociones_temporales'])
                
                # Gráfico temporal de emociones
                st.subheader("📈 Evolución Temporal de Emociones")
                
                emociones = ['feliz', 'triste', 'enojado', 'sorpresa', 'miedo', 'disgusto', 'neutral']
                colores = ['#48bb78', '#4299e1', '#f56565', '#ed8936', '#9f7aea', '#38b2ac', '#a0aec0']
                
                fig_temporal = go.Figure()
                
                for emocion, color in zip(emociones, colores):
                    if emocion in df.columns:
                        fig_temporal.add_trace(go.Scatter(
                            x=df['timestamp'],
                            y=df[emocion],
                            mode='lines+markers',
                            name=emocion.capitalize(),
                            line=dict(color=color, width=2),
                            marker=dict(size=4),
                            hovertemplate=f"<b>{emocion.capitalize()}</b><br>" +
                                        "Tiempo: %{x:.1f}s<br>" +
                                        "Intensidad: %{y:.1%}<extra></extra>"
                        ))
                
                fig_temporal.update_layout(
                    title="Evolución Emocional a lo Largo del Video",
                    xaxis_title="Tiempo (segundos)",
                    yaxis_title="Intensidad Emocional",
                    height=500,
                    hovermode='x unified',
                    yaxis=dict(tickformat='.0%', range=[0, 1])
                )
                
                st.plotly_chart(fig_temporal, use_container_width=True)
                
                # Gráfico de calor (heatmap)
                st.subheader("🌡️ Mapa de Calor Emocional")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Crear matriz para heatmap
                    ventana_temporal = st.slider("Ventana Temporal (segundos)", 5, 30, 10)
                    bins = int(resultados['metadata']['duracion'] / ventana_temporal)
                    
                    if bins > 1:
                        df_heatmap = df.copy()
                        df_heatmap['bin_temporal'] = pd.cut(df_heatmap['timestamp'], bins=bins)
                        
                        # Agrupar por bins temporales
                        heatmap_data = df_heatmap.groupby('bin_temporal')[emociones].mean()
                        
                        fig_heatmap = px.imshow(
                            heatmap_data.T,
                            labels=dict(x="Período Temporal", y="Emociones", color="Intensidad"),
                            title="Intensidad Emocional por Períodos",
                            color_continuous_scale="RdYlBu_r",
                            aspect="auto"
                        )
                        
                        fig_heatmap.update_layout(height=400)
                        st.plotly_chart(fig_heatmap, use_container_width=True)
                
                with col2:
                    # Estadísticas resumidas
                    st.subheader("📊 Estadísticas")
                    
                    for emocion in emociones:
                        if emocion in df.columns:
                            valor_promedio = df[emocion].mean()
                            valor_max = df[emocion].max()
                            
                            st.write(f"**{emocion.capitalize()}**")
                            st.write(f"Promedio: {valor_promedio:.1%}")
                            st.write(f"Máximo: {valor_max:.1%}")
                            st.write("---")
                
                # Análisis de momentos clave
                st.subheader("🎯 Momentos Clave")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    # Momento más feliz
                    if 'feliz' in df.columns:
                        idx_max_feliz = df['feliz'].idxmax()
                        momento_feliz = df.loc[idx_max_feliz]
                        
                        st.metric(
                            "😊 Momento Más Feliz",
                            f"{momento_feliz['timestamp']:.1f}s",
                            f"{momento_feliz['feliz']:.1%}"
                        )
                
                with col2:
                    # Momento más estresante
                    df['estres'] = df.get('enojado', 0) + df.get('miedo', 0) + df.get('triste', 0)
                    idx_max_estres = df['estres'].idxmax()
                    momento_estres = df.loc[idx_max_estres]
                    
                    st.metric(
                        "😰 Momento Más Estresante",
                        f"{momento_estres['timestamp']:.1f}s",
                        f"{momento_estres['estres']:.1%}"
                    )
                
                with col3:
                    # Mayor cambio emocional
                    df_diff = df[emociones].diff().abs().sum(axis=1)
                    idx_max_cambio = df_diff.idxmax()
                    momento_cambio = df.loc[idx_max_cambio]
                    
                    st.metric(
                        "🔄 Mayor Transición",
                        f"{momento_cambio['timestamp']:.1f}s",
                        f"{df_diff.iloc[idx_max_cambio]:.2f}"
                    )
                
                # Gráfico de distribución emocional
                st.subheader("🥧 Distribución Emocional Global")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Pie chart
                    promedios_emociones = {emocion: df[emocion].mean() for emocion in emociones if emocion in df.columns}
                    
                    fig_pie = px.pie(
                        values=list(promedios_emociones.values()),
                        names=list(promedios_emociones.keys()),
                        title="Distribución Promedio de Emociones",
                        color_discrete_sequence=colores
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col2:
                    # Box plot para mostrar variabilidad
                    df_melted = df[emociones + ['timestamp']].melt(
                        id_vars=['timestamp'], 
                        var_name='emocion', 
                        value_name='intensidad'
                    )
                    
                    fig_box = px.box(
                        df_melted, 
                        x='emocion', 
                        y='intensidad',
                        title="Variabilidad por Emoción",
                        color='emocion',
                        color_discrete_sequence=colores
                    )
                    
                    fig_box.update_layout(showlegend=False)
                    st.plotly_chart(fig_box, use_container_width=True)
            
            else:
                st.warning("⚠️ No hay datos de emociones para visualizar")
        
        else:
            st.info("👆 Primero analiza un video en la pestaña 'Análisis de Video'")
    
    with tab3:
        st.header("📋 Reporte Clínico Detallado")
        
        if 'resultados_video' in st.session_state and 'analizador' in st.session_state:
            resultados = st.session_state['resultados_video']
            analizador = st.session_state['analizador']
            
            # Generar reporte
            reporte = analizador.generar_reporte_temporal(resultados)
            
            if reporte:
                # Información del paciente/sesión
                st.subheader("ℹ️ Información de la Sesión")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Contexto**: {contexto.replace('_', ' ').title()}")
                    st.write(f"**Duración**: {resultados['metadata']['duracion']:.1f} segundos")
                    st.write(f"**Frames Analizados**: {len(resultados['frames_analizados'])}")
                
                with col2:
                    st.write(f"**Fecha**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
                    st.write(f"**Intervalo de Análisis**: cada {intervalo_frames} frames")
                    st.write(f"**Sensibilidad**: {sensibilidad}")
                
                if descripcion:
                    st.write(f"**Descripción**: {descripcion}")
                
                st.divider()
                
                # Estadísticas principales
                st.subheader("📊 Análisis Estadístico")
                
                col1, col2, col3, col4 = st.columns(4)
                
                stats = reporte['estadisticas_generales']
                
                with col1:
                    felicidad_prom = stats.get('feliz', {}).get('promedio', 0)
                    st.metric(
                        "😊 Felicidad Promedio",
                        f"{felicidad_prom:.1%}",
                        delta=f"{'Excelente' if felicidad_prom > 0.6 else 'Bueno' if felicidad_prom > 0.3 else 'Bajo'}"
                    )
                
                with col2:
                    estres_prom = (
                        stats.get('enojado', {}).get('promedio', 0) +
                        stats.get('miedo', {}).get('promedio', 0) +
                        stats.get('triste', {}).get('promedio', 0)
                    )
                    st.metric(
                        "😰 Nivel de Estrés",
                        f"{estres_prom:.1%}",
                        delta=f"{'Alto' if estres_prom > 0.4 else 'Moderado' if estres_prom > 0.2 else 'Bajo'}"
                    )
                
                with col3:
                    variabilidad = reporte['patrones_temporales']['variabilidad_emocional']
                    st.metric(
                        "📈 Variabilidad",
                        f"{variabilidad:.2f}",
                        delta=f"{'Alta' if variabilidad > 0.3 else 'Moderada' if variabilidad > 0.15 else 'Baja'}"
                    )
                
                with col4:
                    estabilidad = reporte['patrones_temporales']['estabilidad_temporal']
                    st.metric(
                        "⚖️ Estabilidad",
                        f"{estabilidad:.1%}",
                        delta=f"{'Alta' if estabilidad > 0.7 else 'Moderada' if estabilidad > 0.5 else 'Baja'}"
                    )
                
                # Momentos clave
                st.subheader("🎯 Momentos Significativos")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    momento_feliz = reporte['momentos_clave']['pico_felicidad']
                    st.success(f"😊 **Pico de Felicidad**: {momento_feliz['timestamp']:.1f}s ({momento_feliz['valor']:.1%})")
                
                with col2:
                    momento_negativo = reporte['momentos_clave']['momento_mas_negativo']
                    st.error(f"😔 **Momento Más Desafiante**: {momento_negativo['timestamp']:.1f}s ({momento_negativo['valor']:.1%})")
                
                # Transiciones emocionales
                st.subheader("🔄 Patrones de Transición")
                
                transiciones = reporte['patrones_temporales']['transiciones_frecuentes']
                if transiciones:
                    for i, (transicion, frecuencia) in enumerate(transiciones):
                        st.write(f"{i+1}. **{transicion}**: {frecuencia} veces")
                
                # Recomendaciones clínicas
                st.subheader("💡 Recomendaciones Clínicas")
                
                for rec in reporte['recomendaciones']:
                    tipo = rec['tipo']
                    
                    if tipo == 'positivo':
                        st.success(f"✅ {rec['mensaje']}\n\n**Acción**: {rec['accion']}")
                    elif tipo == 'atencion':
                        st.warning(f"⚠️ {rec['mensaje']}\n\n**Acción**: {rec['accion']}")
                    elif tipo == 'critico':
                        st.error(f"🚨 {rec['mensaje']}\n\n**Acción**: {rec['accion']}")
                    else:
                        st.info(f"💡 {rec['mensaje']}\n\n**Acción**: {rec['accion']}")
                
                # Exportar reporte
                st.subheader("📤 Exportar Reporte")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    # JSON completo
                    reporte_completo = {
                        'metadata': resultados['metadata'],
                        'reporte_clinico': reporte,
                        'fecha_generacion': datetime.now().isoformat()
                    }
                    
                    st.download_button(
                        "📁 Descargar JSON",
                        data=json.dumps(reporte_completo, indent=2, ensure_ascii=False),
                        file_name=f"reporte_emocional_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                        mime="application/json"
                    )
                
                with col2:
                    # CSV de datos temporales
                    if resultados['emociones_temporales']:
                        df_export = pd.DataFrame(resultados['emociones_temporales'])
                        csv_data = df_export.to_csv(index=False)
                        
                        st.download_button(
                            "📊 Descargar CSV",
                            data=csv_data,
                            file_name=f"datos_emocionales_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                            mime="text/csv"
                        )
                
                with col3:
                    # Reporte PDF (placeholder)
                    st.button(
                        "📄 Generar PDF",
                        help="Funcionalidad próximamente disponible",
                        disabled=True
                    )
            
            else:
                st.error("❌ Error al generar el reporte")
        
        else:
            st.info("👆 Primero analiza un video para generar el reporte clínico")
    
    with tab4:
        st.header("🤖 Sugerencias Personalizadas con IA")
        
        if 'resultados_video' in st.session_state and 'analizador' in st.session_state:
            resultados = st.session_state['resultados_video']
            analizador = st.session_state['analizador']
            
            # Verificar si hay API key configurada
            if not gemini_api_key:
                st.warning("⚠️ Por favor configura tu API Key de Gemini en la barra lateral para acceder a sugerencias personalizadas con IA")
                
                st.info("""
                **¿Cómo obtener una API Key de Gemini?**
                1. Ve a [Google AI Studio](https://makersuite.google.com/app/apikey)
                2. Crea una nueva API Key
                3. Copia la key y pégala en la barra lateral
                """)
            else:
                # Configurar IA si no está configurada
                if not analizador.generador_sugerencias:
                    analizador.configurar_ia_sugerencias(gemini_api_key)
                
                # Generar reporte si no existe
                if 'reporte_temporal' not in st.session_state:
                    st.session_state['reporte_temporal'] = analizador.generar_reporte_temporal(resultados)
                
                reporte = st.session_state['reporte_temporal']
                
                if reporte:
                    st.subheader("🎯 Análisis Personalizado")
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.info(f"**Generando sugerencias para**: {tipo_usuario.title()}")
                        st.write(f"**Contexto**: {contexto.replace('_', ' ').title()}")
                        if descripcion:
                            st.write(f"**Actividad**: {descripcion}")
                    
                    with col2:
                        if st.button("🚀 Generar Sugerencias IA", type="primary"):
                            st.session_state['generar_sugerencias'] = True
                    
                    # Generar sugerencias
                    if st.session_state.get('generar_sugerencias', False):
                        with st.spinner("🤖 Analizando datos y generando sugerencias personalizadas..."):
                            sugerencias = analizador.generar_sugerencias_ia(
                                reporte, resultados['metadata'], tipo_usuario
                            )
                            
                            if sugerencias:
                                st.session_state['sugerencias_ia'] = sugerencias
                                st.session_state['generar_sugerencias'] = False
                                st.success("✅ Sugerencias generadas exitosamente!")
                    
                    # Mostrar sugerencias si existen
                    if 'sugerencias_ia' in st.session_state:
                        sugerencias = st.session_state['sugerencias_ia']
                        
                        # Análisis Clínico
                        if sugerencias.get('analisis_clinico'):
                            st.subheader("🩺 Análisis Clínico")
                            st.info(sugerencias['analisis_clinico'])
                        
                        # Recomendaciones Inmediatas
                        if sugerencias.get('recomendaciones_inmediatas'):
                            st.subheader("⚡ Recomendaciones Inmediatas")
                            for i, rec in enumerate(sugerencias['recomendaciones_inmediatas'], 1):
                                st.success(f"**{i}.** {rec}")
                        
                        # Estrategias a Largo Plazo
                        if sugerencias.get('estrategias_largo_plazo'):
                            st.subheader("📈 Estrategias a Largo Plazo")
                            for i, estrategia in enumerate(sugerencias['estrategias_largo_plazo'], 1):
                                st.info(f"**{i}.** {estrategia}")
                        
                        # Recomendaciones para el Entorno
                        if sugerencias.get('recomendaciones_entorno'):
                            st.subheader("🏠 Recomendaciones para el Entorno")
                            for i, rec in enumerate(sugerencias['recomendaciones_entorno'], 1):
                                st.warning(f"**{i}.** {rec}")
                        
                        # Señales de Alerta
                        if sugerencias.get('señales_alerta'):
                            st.subheader("🚨 Señales de Alerta")
                            for i, alerta in enumerate(sugerencias['señales_alerta'], 1):
                                st.error(f"**{i}.** {alerta}")
                        
                        # Recursos Adicionales
                        if sugerencias.get('recursos_adicionales'):
                            st.subheader("📚 Recursos Adicionales")
                            for i, recurso in enumerate(sugerencias['recursos_adicionales'], 1):
                                st.info(f"**{i}.** {recurso}")
                        
                        # Exportar sugerencias
                        st.divider()
                        st.subheader("📤 Exportar Sugerencias")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            # Exportar como JSON
                            sugerencias_export = {
                                'metadata': resultados['metadata'],
                                'sugerencias_ia': sugerencias,
                                'tipo_usuario': tipo_usuario,
                                'fecha_generacion': datetime.now().isoformat()
                            }
                            
                            st.download_button(
                                "📁 Descargar Sugerencias JSON",
                                data=json.dumps(sugerencias_export, indent=2, ensure_ascii=False),
                                file_name=f"sugerencias_ia_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                                mime="application/json"
                            )
                        
                        with col2:
                            # Exportar como texto plano
                            texto_sugerencias = formatear_sugerencias_texto(sugerencias, tipo_usuario, contexto)
                            
                            st.download_button(
                                "📄 Descargar como Texto",
                                data=texto_sugerencias,
                                file_name=f"sugerencias_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                                mime="text/plain"
                            )
                        
                        with col3:
                            if st.button("🔄 Regenerar Sugerencias"):
                                st.session_state['generar_sugerencias'] = True
                                st.rerun()
                
                else:
                    st.error("❌ Error al generar el reporte base")
        
        else:
            st.info("👆 Primero analiza un video para generar sugerencias personalizadas")

if __name__ == "__main__":
    main()