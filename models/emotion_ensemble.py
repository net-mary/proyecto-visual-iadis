# SISTEMA ENSEMBLE PARA RECONOCIMIENTO DE EMOCIONES
# Adaptado para estructura de proyecto principal

import tensorflow as tf
import numpy as np
import cv2
import os
import requests
from tensorflow.keras.models import load_model
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Configurar rutas relativas al proyecto
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')

class EmotionEnsemble:
    def __init__(self):
        self.models = {}
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Crear directorio de modelos si no existe
        os.makedirs(MODELS_DIR, exist_ok=True)
        
        # Cargar detector de rostros
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            print("✓ Detector de rostros cargado")
        except Exception as e:
            print(f"✗ Error cargando detector de rostros: {e}")
            self.face_cascade = None
        
    def download_models(self):
        """Descargar modelos H5 en la carpeta models/"""
        models_info = {
            'model_1': {
                'url': 'https://github.com/atulapra/Emotion-detection/raw/master/model.h5',
                'filename': 'emotion_model_1.h5'
            },
            'model_2': {
                'url': 'https://github.com/petercunha/Emotion-Recognition/raw/master/model.h5',
                'filename': 'emotion_model_2.h5'
            }
        }
        
        print("Descargando modelos H5...")
        print(f"Directorio de modelos: {MODELS_DIR}")
        
        for name, info in models_info.items():
            try:
                model_path = os.path.join(MODELS_DIR, info['filename'])
                
                if not os.path.exists(model_path):
                    print(f"Descargando {name}...")
                    try:
                        response = requests.get(info['url'], timeout=120, stream=True)
                        response.raise_for_status()
                        
                        total_size = int(response.headers.get('content-length', 0))
                        downloaded = 0
                        
                        with open(model_path, 'wb') as f:
                            for chunk in response.iter_content(chunk_size=8192):
                                if chunk:
                                    f.write(chunk)
                                    downloaded += len(chunk)
                                    if total_size > 0:
                                        percent = (downloaded / total_size) * 100
                                        print(f"  Progreso: {percent:.1f}%", end='\r')
                        
                        print(f"\n✓ {name} descargado exitosamente")
                        
                    except requests.exceptions.RequestException as e:
                        print(f"✗ Error descargando {name}: {e}")
                        continue
                    except Exception as e:
                        print(f"✗ Error general descargando {name}: {e}")
                        continue
                else:
                    print(f"✓ {name} ya existe")
                
                # Intentar cargar el modelo
                try:
                    print(f"Cargando {name} en memoria...")
                    model = load_model(model_path)
                    self.models[name] = model
                    print(f"✓ {name} cargado en memoria")
                    
                except Exception as e:
                    print(f"✗ Error cargando {name}: {e}")
                    # Si hay error, eliminar archivo corrupto
                    if os.path.exists(model_path):
                        os.remove(model_path)
                        print(f"  Archivo corrupto eliminado: {info['filename']}")
                    continue
                
            except Exception as e:
                print(f"✗ Error general con {name}: {e}")
        
        success = len(self.models) > 0
        print(f"\n{'✓' if success else '✗'} Ensemble listo con {len(self.models)} modelo(s)")
        return success
    
    def preprocess_face(self, face_img):
        """Preprocesar imagen facial para los modelos"""
        try:
            # Redimensionar a 48x48 (estándar FER)
            face_img = cv2.resize(face_img, (48, 48))
            
            # Normalizar valores de pixel
            face_img = face_img.astype('float32') / 255.0
            
            # Agregar dimensión de canal si es necesario
            if len(face_img.shape) == 2:
                face_img = np.expand_dims(face_img, axis=-1)
            
            # Agregar dimensión de batch
            face_img = np.expand_dims(face_img, axis=0)
            
            return face_img
        except Exception as e:
            print(f"Error en preprocesamiento: {e}")
            return None
    
    def predict_emotion(self, face_img):
        """Predicción usando ensemble de modelos"""
        if not self.models:
            return None, 0
        
        processed_face = self.preprocess_face(face_img)
        if processed_face is None:
            return None, 0
        
        all_predictions = []
        
        for name, model in self.models.items():
            try:
                prediction = model.predict(processed_face, verbose=0)[0]
                all_predictions.append(prediction)
            except Exception as e:
                print(f"Error en predicción {name}: {e}")
                continue
        
        if all_predictions:
            # Promedio de todas las predicciones
            avg_prediction = np.mean(all_predictions, axis=0)
            emotion_idx = np.argmax(avg_prediction)
            confidence = avg_prediction[emotion_idx]
            emotion = self.emotions[emotion_idx]
            return emotion, confidence
        
        return None, 0
    
    def test_system(self):
        """Prueba básica del sistema"""
        print("\n" + "="*40)
        print("PRUEBA DEL SISTEMA")
        print("="*40)
        
        # Verificar modelos
        print(f"Modelos cargados: {len(self.models)}")
        for name in self.models.keys():
            print(f"  - {name}")
        
        # Verificar detector de rostros
        if self.face_cascade is not None:
            print("✓ Detector de rostros: OK")
        else:
            print("✗ Detector de rostros: ERROR")
        
        # Verificar webcam
        try:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                print("✓ Webcam: Disponible")
                cap.release()
            else:
                print("✗ Webcam: No disponible")
        except Exception as e:
            print(f"✗ Webcam: Error - {e}")
    
    def analyze_webcam(self):
        """Análisis en tiempo real con webcam"""
        if not self.models:
            print("Error: No hay modelos cargados")
            return
        
        if self.face_cascade is None:
            print("Error: Detector de rostros no disponible")
            return
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: No se puede acceder a la webcam")
            return
        
        print("="*50)
        print("ANÁLISIS EN TIEMPO REAL INICIADO")
        print("Presiona 'q' para salir")
        print("="*50)
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: No se puede leer frame de la webcam")
                break
            
            frame_count += 1
            
            # Procesar cada 3 frames para mejor rendimiento
            if frame_count % 3 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
                )
                
                for (x, y, w, h) in faces:
                    # Extraer región del rostro
                    face_roi = gray[y:y+h, x:x+w]
                    emotion, confidence = self.predict_emotion(face_roi)
                    
                    if emotion:
                        # Color según confianza
                        if confidence > 0.7:
                            color = (0, 255, 0)  # Verde - Alta confianza
                        elif confidence > 0.5:
                            color = (0, 255, 255)  # Amarillo - Media confianza
                        else:
                            color = (0, 0, 255)  # Rojo - Baja confianza
                        
                        # Dibujar rectángulo y etiqueta
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        label = f"{emotion}: {confidence:.2f}"
                        cv2.putText(frame, label, (x, y-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Información del sistema
            info_text = f"Modelos: {len(self.models)} | Frame: {frame_count}"
            cv2.putText(frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Emotion Detection Ensemble', frame)
            
            # Control de salida
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("Análisis finalizado")

def main():
    """Función principal"""
    print("="*60)
    print("SISTEMA ENSEMBLE - RECONOCIMIENTO DE EMOCIONES FACIALES")
    print("="*60)
    print(f"Directorio de trabajo: {PROJECT_DIR}")
    print(f"Directorio de modelos: {MODELS_DIR}")
    
    # Crear ensemble
    ensemble = EmotionEnsemble()
    
    # Descargar y cargar modelos
    print("\nInicializando sistema...")
    if not ensemble.download_models():
        print("\n❌ Error: No se pudieron cargar los modelos necesarios")
        print("Verifica tu conexión a internet y vuelve a intentar")
        input("Presiona Enter para salir...")
        return
    
    # Menú principal
    while True:
        print("\n" + "="*40)
        print("MENÚ PRINCIPAL")
        print("="*40)
        print("1. Análisis en tiempo real (webcam)")
        print("2. Prueba del sistema")
        print("3. Información detallada")
        print("4. Salir")
        print("="*40)
        
        try:
            option = input("Selecciona una opción (1-4): ").strip()
            
            if option == "1":
                ensemble.analyze_webcam()
            
            elif option == "2":
                ensemble.test_system()
            
            elif option == "3":
                print(f"\nInformación del Sistema:")
                print(f"  Directorio: {PROJECT_DIR}")
                print(f"  Modelos cargados: {len(ensemble.models)}")
                print(f"  Emociones detectables: {len(ensemble.emotions)}")
                print(f"  Lista de emociones: {', '.join(ensemble.emotions)}")
                for name in ensemble.models.keys():
                    print(f"    - {name}")
            
            elif option == "4":
                print("¡Hasta luego! 👋")
                break
            
            else:
                print("❌ Opción no válida. Selecciona 1-4.")
                
        except KeyboardInterrupt:
            print("\n\n🛑 Interrumpido por el usuario")
            break
        except Exception as e:
            print(f"❌ Error inesperado: {e}")

if __name__ == "__main__":
    main()