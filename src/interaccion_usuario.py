import os
import requests
import json
from datetime import datetime

# --- CÓDIGO EXISTENTE PARA GENERAR EL PROMPT Y GUARDAR EL REGISTRO ---

def generar_prompt(emocion_dominante, respuesta_padre):
    prompt = ""
    if emocion_dominante == "Feliz":
        prompt = f"Un niño siente alegría. El padre dice que estaba '{respuesta_padre}'. Dame 3 recomendaciones para fomentar esa emoción."
    elif emocion_dominante == "Triste":
        prompt = f"Un niño siente tristeza. El padre dice que la causa fue '{respuesta_padre}'. Dame 3 recomendaciones con ayudas visuales para ayudarlo a manejar la frustración y la tristeza."
    elif emocion_dominante == "Enojado":
        prompt = f"Un niño siente enojo. El padre dice que la causa fue '{respuesta_padre}'. Dame 3 instrucciones para ayudarlo a calmarse y expresar su enojo de forma saludable."
    else:
        prompt = f"Un niño siente {emocion_dominante}. El padre dice que la causa fue '{respuesta_padre}'. Dame 3 recomendaciones."
    return prompt

def guardar_interaccion(nombre_usuario, emocion, respuesta, guia_generada):
    log_dir = '../data/'
    log_file_path = os.path.join(log_dir, f'registro_{nombre_usuario}.txt')
    
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    with open(log_file_path, 'a') as f:
        f.write("-------------------------------------\n")
        f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Emoción: {emocion}\n")
        f.write(f"Respuesta del padre: {respuesta}\n")
        f.write(f"Guía generada por IA: {guia_generada}\n")
        f.write("-------------------------------------\n\n")
    print(f"\n¡Interacción guardada en {log_file_path}!")

# --- CÓDIGO ACTUALIZADO PARA LA INTEGRACIÓN CON LA API GRATUITA DE GEMINI ---

def obtener_guia_de_ia(prompt):
    # ¡CAMBIO IMPORTANTE! Ahora usamos la API gratuita de Gemini
    # Necesitas obtener tu API key de Google AI Studio: https://makersuite.google.com/app/apikey
    
    API_KEY = "AIzaSyDyocn9NNhObUoOsNJYOrBCo_ouwydNQMA"
    
    # URL correcta para la API gratuita de Gemini - volvemos a flash que es más rápido
    API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
    
    headers = {
        "Content-Type": "application/json"
    }
    
    # Estructura de datos correcta para la API gratuita
    body = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 150
        }
    }
    
    # Agregar la API key como parámetro en la URL
    url_with_key = f"{API_URL}?key={API_KEY}"
    
    # Reintentar hasta 3 veces si hay error 503
    for intento in range(3):
        try:
            print(f"Intento {intento + 1}/3 - Consultando a la IA...")
            response = requests.post(url_with_key, headers=headers, json=body)
            
            # Agregar información de debugging
            print(f"Status Code: {response.status_code}")
            
            if response.status_code == 503:
                print("Servidor sobrecargado, reintentando en 2 segundos...")
                import time
                time.sleep(2)
                continue
            
            if response.status_code != 200:
                print(f"Error Response: {response.text}")
            
            response.raise_for_status()
            
            response_data = response.json()
            
            # Estructura de respuesta para la API gratuita
            guia = response_data['candidates'][0]['content']['parts'][0]['text']
            return guia
            
        except requests.exceptions.HTTPError as e:
            if response.status_code == 404:
                return "Error 404: Verifica que tu API key sea correcta y esté habilitada para la API de Gemini."
            elif response.status_code == 403:
                return "Error 403: Tu API key no tiene permisos o ha excedido el límite gratuito."
            elif response.status_code == 503 and intento < 2:
                print("Error 503: Servidor sobrecargado, reintentando...")
                continue
            else:
                return f"Error HTTP {response.status_code}: {e}"
        except requests.exceptions.RequestException as e:
            if intento < 2:
                print("Error de conexión, reintentando...")
                continue
            return f"Error al conectar con la IA después de 3 intentos: {e}"
        except (KeyError, IndexError) as e:
            return f"Error: No se pudo analizar la respuesta de la IA: {e}"
    
    return "Error: No se pudo obtener respuesta después de 3 intentos. El servidor está muy ocupado."

# --- PROGRAMA PRINCIPAL ---
print("¡Bienvenido al sistema de guía visual! Este es tu proyecto final.")
print("\n*** INSTRUCCIONES IMPORTANTES ***")
print("1. Ve a https://makersuite.google.com/app/apikey")
print("2. Crea una API key gratuita")
print("3. Reemplaza 'TU_API_KEY_AQUI' en el código con tu API key real")
print("4. La API gratuita tiene límites de uso pero es suficiente para pruebas")
print("*********************************\n")

nombre_del_usuario = input("Por favor, ingresa tu nombre para personalizar tu experiencia: ")

emocion_dominante = "Triste"
respuesta_del_padre = "no le di lo que queria"

prompt_final = generar_prompt(emocion_dominante, respuesta_del_padre)
guia_final = obtener_guia_de_ia(prompt_final)

print("\n--- Guía Generada por IA ---")
print(guia_final)
print("-----------------------------")
guardar_interaccion(nombre_del_usuario, emocion_dominante, respuesta_del_padre, guia_final)