from fastapi import APIRouter, HTTPException, Depends, UploadFile, File
from fastapi.responses import StreamingResponse
from typing import List
import logging
from datetime import datetime
import base64
import cv2
import numpy as np
import asyncio
import threading
import time

from app.models.schemas import (
    EmotionAnalysisRequest, EmotionMetric, EmotionDistribution,
    HealthCheck, SessionSummary
)
from app.models.yolo_detector import YOLODetector
from app.models.emotion_classifier import EmotionClassifier
from app.services.aggregator import EmotionAggregator
from app.services.alert_service import AlertService
from app.services.emotion_storage import emotion_storage
from app.utils.image_processing import base64_to_image, validate_image
from app.database.mongodb import get_database

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/emotion", tags=["emotion"])

# Variables globales para control de cámara
camera_active = False
camera_thread = None
camera_stop_event = threading.Event()
current_cap = None
current_frame = None
current_session_id = None

# Instancias globales de los servicios
yolo_detector = None
emotion_classifier = None
aggregator = EmotionAggregator()
alert_service = AlertService()

def get_yolo_detector():
    global yolo_detector
    if yolo_detector is None:
        yolo_detector = YOLODetector()
    return yolo_detector

def get_emotion_classifier():
    global emotion_classifier
    if emotion_classifier is None:
        emotion_classifier = EmotionClassifier()
    return emotion_classifier

@router.get("/health", response_model=HealthCheck)
async def health_check():
    """Verifica el estado del sistema"""
    try:
        db = get_database()
        
        # Verificar conexión a base de datos
        await db.command("ping")
        db_connected = True
        
        # Verificar modelos cargados
        yolo = get_yolo_detector()
        classifier = get_emotion_classifier()
        models_loaded = yolo.is_model_loaded() and classifier.is_model_loaded()
        
        # Contar sesiones activas
        active_sessions = await db.sessions.count_documents({"status": "active"})
        
        return HealthCheck(
            status="healthy" if db_connected and models_loaded else "degraded",
            timestamp=datetime.utcnow(),
            database_connected=db_connected,
            models_loaded=models_loaded,
            active_sessions=active_sessions
        )
        
    except Exception as e:
        logger.error(f"Error en health check: {e}")
        return HealthCheck(
            status="unhealthy",
            timestamp=datetime.utcnow(),
            database_connected=False,
            models_loaded=False,
            active_sessions=0
        )

@router.post("/analyze", response_model=EmotionMetric)
async def analyze_emotion(
    request: EmotionAnalysisRequest,
    yolo: YOLODetector = Depends(get_yolo_detector),
    classifier: EmotionClassifier = Depends(get_emotion_classifier)
):
    """
    Analiza un frame de video y devuelve distribución emocional
    """
    try:
        # Convertir base64 a imagen
        image = base64_to_image(request.frame_data)
        if image is None:
            raise HTTPException(status_code=400, detail="No se pudo procesar la imagen")
        
        # Validar imagen
        if not validate_image(image):
            raise HTTPException(status_code=400, detail="Imagen inválida")
        
        # Detectar rostros
        faces = yolo.detect_faces(image)
        if not faces:
            logger.info("No se detectaron rostros en el frame")
            return EmotionMetric(
                session_id=request.session_id,
                timestamp=datetime.utcnow(),
                emotion_distribution=EmotionDistribution(
                    frustracion=0.0,
                    tristeza=0.0,
                    enojo=0.0,
                    desmotivacion=0.0,
                    atencion_baja=100.0
                ),
                total_faces_detected=0,
                average_confidence=0.0
            )
        
        # Clasificar emociones para cada rostro
        detections = []
        total_confidence = 0.0
        
        for face_coords in faces:
            x, y, width, height, confidence = face_coords
            total_confidence += confidence
            
            # Extraer ROI del rostro
            face_roi = yolo.extract_face_roi(image, (x, y, width, height))
            if face_roi is not None:
                # Clasificar emoción
                emotion, emotion_confidence = classifier.classify_emotion(face_roi)
                detections.append({
                    "emotion": emotion,
                    "confidence": emotion_confidence,
                    "timestamp": datetime.utcnow()
                })
        
        # Agregar emociones
        emotion_distribution = aggregator.aggregate_emotions(detections)
        
        # Calcular confianza promedio
        avg_confidence = total_confidence / len(faces) if faces else 0.0
        
        # Crear métrica
        metric = EmotionMetric(
            session_id=request.session_id,
            timestamp=datetime.utcnow(),
            emotion_distribution=emotion_distribution,
            total_faces_detected=len(faces),
            average_confidence=avg_confidence
        )
        
        # Guardar en base de datos
        db = get_database()
        metric_dict = metric.dict()
        metric_dict["_id"] = None  # MongoDB generará el ID
        result = await db.emotion_metrics.insert_one(metric_dict)
        metric.id = str(result.inserted_id)
        
        # Verificar umbrales y generar alertas
        metrics_data = {
            "session_id": request.session_id,
            "emotion_distribution": emotion_distribution.dict(),
            "timestamp": metric.timestamp
        }
        alerts = alert_service.check_thresholds(metrics_data)
        
        if alerts:
            logger.info(f"Generadas {len(alerts)} alertas para sesión {request.session_id}")
        
        return metric
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analizando emoción: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


def camera_worker():
    """Worker thread para captura de video"""
    global current_cap, camera_active, current_session_id
    
    try:
        # Crear nueva instancia de cámara
        current_cap = cv2.VideoCapture(0)
        
        if not current_cap.isOpened():
            logger.error("No se pudo abrir la cámara")
            camera_active = False
            return
        
        # Configurar resolución de cámara
        current_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        current_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        current_cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Obtener instancias de los modelos
        yolo = get_yolo_detector()
        emotion_classifier = get_emotion_classifier()
        
        logger.info("Cámara iniciada correctamente")
        
        # Contador para guardar datos cada cierto tiempo
        frame_count = 0
        emotion_counts = {
            "enojo": 0, "tristeza": 0, "asco": 0, "miedo": 0,
            "felicidad": 0, "sorpresa": 0, "neutral": 0
        }
        
        while camera_active and not camera_stop_event.is_set():
            ret, frame = current_cap.read()
            if not ret:
                logger.warning("No se pudo leer frame de la cámara")
                break
            
            frame_count += 1
            
            # Preprocesar frame
            frame = yolo.preprocess_frame(frame)
            
            # Detectar rostros con YOLO
            faces = yolo.detect_faces(frame)
            
            # Dibujar información del sistema
            cv2.putText(frame, "YOLO + DeepFace Detection", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Faces detected: {len(faces)}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Procesar cada rostro detectado
            for i, (x, y, w, h, confidence) in enumerate(faces):
                # Extraer ROI del rostro
                face_roi = yolo.extract_face_roi(frame, (x, y, w, h))
                
                if face_roi is not None and face_roi.size > 0:
                    # Clasificar emoción con DeepFace
                    emotion, emotion_confidence = emotion_classifier.classify_emotion(face_roi)
                    
                    # Contar emociones para estadísticas
                    if emotion in emotion_counts:
                        emotion_counts[emotion] += 1
                    
                    # Guardar detección individual si hay sesión activa
                    if current_session_id:
                        try:
                            # Ejecutar de forma asíncrona en un nuevo loop
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                            loop.run_until_complete(
                                emotion_storage.save_emotion_detection(
                                    session_id=current_session_id,
                                    emotion=emotion,
                                    confidence=emotion_confidence,
                                    face_count=len(faces),
                                    metadata={
                                        "yolo_confidence": confidence,
                                        "frame_count": frame_count,
                                        "timestamp": datetime.utcnow().isoformat()
                                    }
                                )
                            )
                            loop.close()
                        except Exception as e:
                            logger.error(f"Error guardando detección: {e}")
                    
                    # Definir colores según la emoción
                    color_map = {
                        "enojo": (0, 0, 255),            # Rojo
                        "tristeza": (255, 0, 0),         # Azul
                        "asco": (0, 255, 255),           # Amarillo
                        "miedo": (128, 0, 128),          # Púrpura
                        "felicidad": (0, 255, 0),        # Verde
                        "sorpresa": (255, 165, 0),       # Naranja
                        "neutral": (128, 128, 128)       # Gris
                    }
                    
                    color = color_map.get(emotion, (0, 255, 0))  # Verde por defecto
                    
                    # Dibujar rectángulo alrededor del rostro
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                    
                    # Dibujar etiqueta de emoción
                    label = f"{emotion.replace('_', ' ').title()}: {emotion_confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    
                    # Fondo para el texto
                    cv2.rectangle(frame, (x, y-35), (x + label_size[0] + 10, y-5), color, -1)
                    
                    # Texto de la emoción
                    cv2.putText(frame, label, (x+5, y-15), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Información de confianza YOLO
                    yolo_label = f"YOLO: {confidence:.2f}"
                    cv2.putText(frame, yolo_label, (x+5, y+h+20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Mostrar mensaje si no hay rostros
            if len(faces) == 0:
                cv2.putText(frame, "No faces detected", (10, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "Position your face in front of the camera", (10, 130), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Guardar estadísticas agregadas cada 30 frames (aproximadamente 1 segundo)
            if frame_count % 30 == 0 and current_session_id and sum(emotion_counts.values()) > 0:
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(
                        emotion_storage.save_aggregated_emotions(
                            session_id=current_session_id,
                            emotion_counts=emotion_counts.copy(),
                            total_detections=sum(emotion_counts.values()),
                            time_window_minutes=1
                        )
                    )
                    loop.close()
                    
                    # Resetear contadores
                    emotion_counts = {emotion: 0 for emotion in emotion_counts}
                except Exception as e:
                    logger.error(f"Error guardando estadísticas agregadas: {e}")
            
            # Almacenar frame para el stream
            global current_frame
            current_frame = frame
            
            # Control de FPS
            time.sleep(0.033)  # ~30 FPS
            
    except Exception as e:
        logger.error(f"Error en worker de cámara: {e}")
    finally:
        if current_cap:
            current_cap.release()
            current_cap = None
        camera_active = False
        logger.info("Cámara detenida")

def generate_frames():
    """Genera frames de video con detección de emociones en tiempo real"""
    global current_frame, camera_active
    
    # Esperar a que la cámara esté activa
    max_wait = 10  # 10 segundos máximo
    wait_count = 0
    
    while not camera_active and wait_count < max_wait:
        time.sleep(0.1)
        wait_count += 1
    
    if not camera_active:
        # Frame de error si no se puede iniciar
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "Error: Camara no disponible", (150, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, "Presiona 'Iniciar Camara'", (180, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret:
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        return
    
    # Generar frames mientras la cámara esté activa
    while camera_active:
        if current_frame is not None:
            # Codificar frame como JPEG
            ret, buffer = cv2.imencode('.jpg', current_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            # Frame de espera
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Iniciando camara...", (200, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(0.033)  # ~30 FPS

@router.get("/video-stream")
async def video_stream():
    """
    Stream de video en tiempo real con detección de emociones
    """
    try:
        return StreamingResponse(
            generate_frames(),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )
    except Exception as e:
        logger.error(f"Error iniciando stream de video: {e}")
        raise HTTPException(status_code=500, detail="Error iniciando cámara")

@router.post("/start-camera")
async def start_camera():
    """
    Inicia la cámara y verifica que esté funcionando
    """
    global camera_active, camera_thread, camera_stop_event
    
    try:
        if camera_active:
            return {"message": "Cámara ya está activa", "status": "active"}
        
        # Detener cualquier proceso anterior
        if camera_thread and camera_thread.is_alive():
            camera_stop_event.set()
            camera_thread.join(timeout=2)
        
        # Limpiar frame anterior
        current_frame = None
        
        # Resetear eventos
        camera_stop_event.clear()
        camera_active = True
        
        # Iniciar nuevo thread de cámara
        camera_thread = threading.Thread(target=camera_worker, daemon=True)
        camera_thread.start()
        
        # Esperar un momento para que la cámara se inicialice
        time.sleep(1)
        
        return {"message": "Cámara iniciada correctamente", "status": "active"}
    except Exception as e:
        logger.error(f"Error iniciando cámara: {e}")
        camera_active = False
        raise HTTPException(status_code=500, detail="Error interno del servidor")

@router.post("/stop-camera")
async def stop_camera():
    """
    Detiene la cámara
    """
    global camera_active, camera_thread, camera_stop_event, current_frame
    
    try:
        if not camera_active:
            return {"message": "Cámara ya está detenida", "status": "stopped"}
        
        # Detener la cámara
        camera_active = False
        camera_stop_event.set()
        
        # Limpiar frame actual
        current_frame = None
        
        # Esperar a que el thread termine
        if camera_thread and camera_thread.is_alive():
            camera_thread.join(timeout=3)
        
        # Limpiar referencias
        camera_thread = None
        
        return {"message": "Cámara detenida correctamente", "status": "stopped"}
    except Exception as e:
        logger.error(f"Error deteniendo cámara: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")

@router.get("/camera-status")
async def get_camera_status():
    """
    Obtiene el estado actual de la cámara
    """
    global camera_active, camera_thread
    
    return {
        "active": camera_active,
        "thread_alive": camera_thread.is_alive() if camera_thread else False,
        "status": "active" if camera_active else "stopped"
    }

@router.post("/create-session")
async def create_session(session_data: dict):
    """
    Crea una nueva sesión de análisis de emociones
    """
    global current_session_id
    
    try:
        if not current_session_id:
            # Crear nueva sesión
            session_id = f"session_{int(datetime.utcnow().timestamp())}"
            current_session_id = session_id
            
            # Guardar sesión en la base de datos
            db = await get_database()
            session_doc = {
                "_id": session_id,
                "teacher_id": session_data.get("teacher_id", "default_teacher"),
                "class_name": session_data.get("class_name", "Clase Demo"),
                "subject": session_data.get("subject", "General"),
                "start_time": datetime.utcnow(),
                "status": "active",
                "notes": session_data.get("notes", ""),
                "created_at": datetime.utcnow()
            }
            
            await db.sessions.insert_one(session_doc)
            
            return {
                "session_id": session_id,
                "message": "Sesión creada correctamente",
                "status": "active"
            }
        else:
            return {
                "session_id": current_session_id,
                "message": "Ya hay una sesión activa",
                "status": "active"
            }
            
    except Exception as e:
        logger.error(f"Error creando sesión: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")

@router.post("/end-session")
async def end_session():
    """
    Termina la sesión actual
    """
    global current_session_id
    
    try:
        if current_session_id:
            # Actualizar sesión en la base de datos
            db = await get_database()
            await db.sessions.update_one(
                {"_id": current_session_id},
                {
                    "$set": {
                        "end_time": datetime.utcnow(),
                        "status": "completed",
                        "updated_at": datetime.utcnow()
                    }
                }
            )
            
            session_id = current_session_id
            current_session_id = None
            
            return {
                "session_id": session_id,
                "message": "Sesión terminada correctamente",
                "status": "completed"
            }
        else:
            return {
                "message": "No hay sesión activa",
                "status": "no_session"
            }
            
    except Exception as e:
        logger.error(f"Error terminando sesión: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@router.get("/current-stats")
async def get_current_stats():
    """
    Obtiene estadísticas actuales del sistema
    """
    try:
        # Obtener estadísticas de la sesión más reciente
        db = get_database()
        
        # Buscar la sesión activa más reciente
        active_session = await db.sessions.find_one(
            {"status": "active"},
            sort=[("start_time", -1)]
        )
        
        if not active_session:
            # Si no hay sesión activa, devolver estadísticas vacías
            return {
                "frustracion": 0,
                "tristeza": 0,
                "enojo": 0,
                "desmotivacion": 0,
                "atencion_baja": 0,
                "total_detections": 0,
                "active_session": None
            }
        
        # Obtener métricas de la última hora
        from datetime import datetime, timedelta
        one_hour_ago = datetime.utcnow() - timedelta(hours=1)
        
        metrics = await db.emotion_metrics.find(
            {
                "session_id": active_session["_id"],
                "timestamp": {"$gte": one_hour_ago}
            }
        ).to_list(length=100)
        
        # Calcular promedios
        if metrics:
            total_frustracion = sum(m["emotion_distribution"]["frustracion"] for m in metrics)
            total_tristeza = sum(m["emotion_distribution"]["tristeza"] for m in metrics)
            total_enojo = sum(m["emotion_distribution"]["enojo"] for m in metrics)
            total_desmotivacion = sum(m["emotion_distribution"]["desmotivacion"] for m in metrics)
            total_atencion_baja = sum(m["emotion_distribution"]["atencion_baja"] for m in metrics)
            
            count = len(metrics)
            
            return {
                "frustracion": int(total_frustracion / count * 100),
                "tristeza": int(total_tristeza / count * 100),
                "enojo": int(total_enojo / count * 100),
                "desmotivacion": int(total_desmotivacion / count * 100),
                "atencion_baja": int(total_atencion_baja / count * 100),
                "total_detections": count,
                "active_session": str(active_session["_id"])
            }
        else:
            return {
                "frustracion": 0,
                "tristeza": 0,
                "enojo": 0,
                "desmotivacion": 0,
                "atencion_baja": 0,
                "total_detections": 0,
                "active_session": str(active_session["_id"])
            }
        
    except Exception as e:
        logger.error(f"Error obteniendo estadísticas actuales: {e}")
        return {
            "frustracion": 0,
            "tristeza": 0,
            "enojo": 0,
            "desmotivacion": 0,
            "atencion_baja": 0,
            "total_detections": 0,
            "active_session": None
        }
