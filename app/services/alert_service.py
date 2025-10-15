from typing import List, Dict, Any, Optional
from datetime import datetime
import logging
from app.models.schemas import EmotionType, SeverityLevel
from app.database.mongodb import get_database
from app.config.settings import settings

logger = logging.getLogger(__name__)

class AlertService:
    def __init__(self):
        self.db = get_database()
        self.thresholds = self._load_thresholds()
    
    def _load_thresholds(self) -> Dict[str, Dict[str, int]]:
        """Carga umbrales desde configuración"""
        return {
            "frustracion": {
                "medium": settings.frustration_threshold_medium,
                "high": settings.frustration_threshold_high,
                "critical": settings.frustration_threshold_critical
            },
            "tristeza": {
                "medium": settings.sadness_threshold_medium,
                "high": settings.sadness_threshold_high,
                "critical": settings.sadness_threshold_critical
            },
            "enojo": {
                "medium": settings.anger_threshold_medium,
                "high": settings.anger_threshold_high,
                "critical": settings.anger_threshold_critical
            },
            "desmotivacion": {
                "medium": settings.demotivation_threshold_medium,
                "high": settings.demotivation_threshold_high,
                "critical": settings.demotivation_threshold_critical
            },
            "atencion_baja": {
                "medium": settings.low_attention_threshold_medium,
                "high": settings.low_attention_threshold_high,
                "critical": settings.low_attention_threshold_critical
            }
        }
    
    def check_thresholds(self, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Evalúa métricas contra umbrales configurados
        
        Args:
            metrics: Métricas emocionales actuales
            
        Returns:
            Lista de alertas generadas
        """
        try:
            alerts = []
            session_id = metrics.get("session_id")
            emotion_distribution = metrics.get("emotion_distribution", {})
            timestamp = metrics.get("timestamp", datetime.utcnow())
            
            if not session_id:
                logger.warning("No se proporcionó session_id en métricas")
                return alerts
            
            # Verificar cada emoción
            for emotion_type in EmotionType:
                emotion_key = emotion_type.value
                current_value = emotion_distribution.get(emotion_key, 0.0)
                
                # Verificar si supera algún umbral
                severity = self._determine_severity(emotion_key, current_value)
                
                if severity != SeverityLevel.LOW:
                    # Verificar si ya existe una alerta similar activa
                    existing_alert = self._get_active_alert(session_id, emotion_type)
                    
                    if not existing_alert:
                        # Crear nueva alerta
                        alert = self.create_alert(
                            session_id=session_id,
                            emotion_type=emotion_type,
                            current_value=current_value,
                            severity=severity,
                            timestamp=timestamp
                        )
                        
                        if alert:
                            logger.info(f"Alerta creada: {emotion_type.value} {current_value}% - {severity.value}")
            
            return alerts
            
        except Exception as e:
            logger.error(f"Error verificando umbrales: {e}")
            return []
    
    def create_alert(self, session_id: str, emotion_type: EmotionType, 
                    current_value: float, severity: SeverityLevel, 
                    timestamp: datetime) -> Optional[Dict[str, Any]]:
        """
        Crea una nueva alerta en la base de datos
        
        Args:
            session_id: ID de la sesión
            emotion_type: Tipo de emoción
            current_value: Valor actual de la emoción
            severity: Nivel de severidad
            timestamp: Timestamp de la alerta
            
        Returns:
            Alerta creada o None si hay error
        """
        try:
            # Determinar umbral superado
            threshold_exceeded = self._get_threshold_value(emotion_type.value, severity)
            
            alert_data = {
                "session_id": session_id,
                "timestamp": timestamp,
                "emotion_type": emotion_type.value,
                "threshold_exceeded": threshold_exceeded,
                "current_value": current_value,
                "severity": severity.value,
                "acknowledged": False,
                "acknowledged_at": None,
                "acknowledged_by": None
            }
            
            result = self.db.alerts.insert_one(alert_data)
            
            if result.inserted_id:
                alert = {
                    "id": str(result.inserted_id),
                    "session_id": session_id,
                    "timestamp": timestamp,
                    "emotion_type": emotion_type,
                    "threshold_exceeded": threshold_exceeded,
                    "current_value": current_value,
                    "severity": severity,
                    "acknowledged": False
                }
                
                # Notificar al docente
                self.notify_teacher(alert)
                
                return alert
            
            return None
            
        except Exception as e:
            logger.error(f"Error creando alerta: {e}")
            return None
    
    
    def notify_teacher(self, alert: Dict[str, Any]):
        """
        Envía notificación al dashboard del docente vía WebSocket
        
        Args:
            alert: Alerta a notificar
        """
        try:
            # En un sistema real, aquí enviarías la notificación via WebSocket
            # Por ahora, solo loggeamos la notificación
            logger.info(f"Notificación enviada al docente: {alert['emotion_type'].value} - {alert['severity'].value}")
            
            # TODO: Implementar notificación WebSocket real
            # websocket_manager.broadcast_to_session(alert.session_id, {
            #     "type": "alert",
            #     "data": alert.dict()
            # })
            
        except Exception as e:
            logger.error(f"Error enviando notificación: {e}")
    
    def _determine_severity(self, emotion_type: str, value: float) -> SeverityLevel:
        """
        Determina el nivel de severidad basado en el valor y umbrales
        
        Args:
            emotion_type: Tipo de emoción
            value: Valor actual
            
        Returns:
            Nivel de severidad
        """
        if emotion_type not in self.thresholds:
            return SeverityLevel.LOW
        
        thresholds = self.thresholds[emotion_type]
        
        if value >= thresholds["critical"]:
            return SeverityLevel.CRITICAL
        elif value >= thresholds["high"]:
            return SeverityLevel.HIGH
        elif value >= thresholds["medium"]:
            return SeverityLevel.MEDIUM
        else:
            return SeverityLevel.LOW
    
    def _get_threshold_value(self, emotion_type: str, severity: SeverityLevel) -> float:
        """
        Obtiene el valor del umbral para una emoción y severidad
        
        Args:
            emotion_type: Tipo de emoción
            severity: Nivel de severidad
            
        Returns:
            Valor del umbral
        """
        if emotion_type not in self.thresholds:
            return 0.0
        
        thresholds = self.thresholds[emotion_type]
        severity_key = severity.value
        
        return thresholds.get(severity_key, 0.0)
    
    def _get_active_alert(self, session_id: str, emotion_type: EmotionType) -> Optional[Dict[str, Any]]:
        """
        Verifica si ya existe una alerta activa para la emoción en la sesión
        
        Args:
            session_id: ID de la sesión
            emotion_type: Tipo de emoción
            
        Returns:
            Alerta existente o None
        """
        try:
            return self.db.alerts.find_one({
                "session_id": session_id,
                "emotion_type": emotion_type.value,
                "acknowledged": False
            })
        except Exception as e:
            logger.error(f"Error verificando alerta existente: {e}")
            return None
    
