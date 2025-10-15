#!/usr/bin/env python3
"""
Script para descargar automáticamente los modelos necesarios para el sistema de análisis de emociones.
"""

import os
import cv2
import requests
from pathlib import Path
from ultralytics import YOLO

def download_yolo_model():
    """Descarga el modelo YOLO para detección de rostros."""
    print("🤖 Descargando modelo YOLO...")
    
    try:
        # Descargar YOLOv8 nano (más ligero)
        model = YOLO('yolov8n.pt')
        model_path = Path("model_files/yolov8n.pt")
        model_path.parent.mkdir(exist_ok=True)
        
        # Guardar el modelo
        model.save(str(model_path))
        print(f"✅ Modelo YOLO descargado: {model_path}")
        return str(model_path)
        
    except Exception as e:
        print(f"❌ Error descargando YOLO: {e}")
        return None

def download_haar_cascade():
    """Descarga el clasificador Haar Cascade."""
    print("🎭 Descargando Haar Cascade...")
    
    try:
        # Obtener la ruta del clasificador Haar Cascade de OpenCV
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        # Verificar si existe
        if os.path.exists(cascade_path):
            # Copiar a nuestro directorio model_files
            models_dir = Path("model_files")
            models_dir.mkdir(exist_ok=True)
            
            import shutil
            dest_path = models_dir / "haarcascade_frontalface_default.xml"
            shutil.copy2(cascade_path, dest_path)
            
            print(f"✅ Haar Cascade copiado: {dest_path}")
            return str(dest_path)
        else:
            print("❌ No se encontró el clasificador Haar Cascade en OpenCV")
            return None
            
    except Exception as e:
        print(f"❌ Error con Haar Cascade: {e}")
        return None

def download_emotion_models():
    """Descarga modelos adicionales para clasificación de emociones."""
    print("😊 Descargando modelos de emociones...")
    
    # URLs de modelos pre-entrenados para emociones
    emotion_models = {
        "emotion_model.h5": "https://github.com/oarriaga/face_classification/raw/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5",
        "emotion_labels.json": "https://raw.githubusercontent.com/oarriaga/face_classification/master/src/utils/emotion_labels.py"
    }
    
    models_dir = Path("model_files")
    models_dir.mkdir(exist_ok=True)
    
    for filename, url in emotion_models.items():
        try:
            print(f"📥 Descargando {filename}...")
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            file_path = models_dir / filename
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print(f"✅ {filename} descargado exitosamente")
            
        except Exception as e:
            print(f"⚠️ No se pudo descargar {filename}: {e}")

def create_model_info():
    """Crea un archivo de información sobre los modelos."""
    info_content = """# Modelos de IA para Análisis de Emociones

## Modelos incluidos:

### 1. YOLO (Detección de rostros)
- **Archivo:** yolov8n.pt
- **Propósito:** Detectar rostros en tiempo real
- **Tamaño:** ~6MB
- **Precisión:** Alta

### 2. Haar Cascade (Detección facial)
- **Archivo:** haarcascade_frontalface_default.xml
- **Propósito:** Detección rápida de rostros
- **Tamaño:** ~1MB
- **Velocidad:** Muy rápida

### 3. Modelos de Emociones (Opcional)
- **Archivo:** emotion_model.h5
- **Propósito:** Clasificación de emociones
- **Tamaño:** ~10MB
- **Emociones:** 7 categorías

## Uso:
Los modelos se cargan automáticamente cuando se inicia la API.
No es necesario descargarlos manualmente.
"""
    
    with open("models/README.md", "w", encoding="utf-8") as f:
        f.write(info_content)
    
    print("📝 Archivo de información creado: models/README.md")

def main():
    """Función principal para descargar todos los modelos."""
    print("🚀 Iniciando descarga de modelos de IA...")
    print("=" * 50)
    
    # Crear directorio model_files si no existe
    Path("model_files").mkdir(exist_ok=True)
    
    # Descargar modelos
    yolo_path = download_yolo_model()
    haar_path = download_haar_cascade()
    
    # Descargar modelos de emociones (opcional)
    try:
        download_emotion_models()
    except Exception as e:
        print(f"⚠️ Modelos de emociones no disponibles: {e}")
    
    # Crear archivo de información
    create_model_info()
    
    print("=" * 50)
    print("✅ Descarga de modelos completada!")
    print(f"📁 Modelos guardados en: {Path('model_files').absolute()}")
    
    if yolo_path and haar_path:
        print("🎉 Todos los modelos principales están listos!")
    else:
        print("⚠️ Algunos modelos no se pudieron descargar")

if __name__ == "__main__":
    main()
