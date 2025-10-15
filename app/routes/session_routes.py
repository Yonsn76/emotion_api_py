from fastapi import APIRouter, HTTPException
from typing import Optional
import logging
from datetime import datetime
from bson import ObjectId

from app.models.schemas import (
    SessionCreate, Session, SessionSummary, SessionStatus
)
from app.database.mongodb import get_database

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/session", tags=["session"])

@router.post("/start", response_model=Session)
async def start_session(session_data: SessionCreate):
    """
    Inicia una nueva sesión de monitoreo
    """
    try:
        db = get_database()
        
        # Verificar que no hay otra sesión activa para el mismo docente
        existing_session = await db.sessions.find_one({
            "teacher_id": session_data.teacher_id,
            "status": "active"
        })
        
        if existing_session:
            raise HTTPException(
                status_code=400, 
                detail="Ya existe una sesión activa para este docente"
            )
        
        # Crear nueva sesión
        session = Session(
            teacher_id=session_data.teacher_id,
            class_name=session_data.class_name,
            subject=session_data.subject,
            start_time=datetime.utcnow(),
            status=SessionStatus.ACTIVE,
            metadata={
                "notes": session_data.notes,
                "consent_obtained": True,  # En un sistema real, verificar consentimiento
                "created_at": datetime.utcnow()
            }
        )
        
        # Guardar en base de datos
        session_dict = session.dict()
        session_dict["_id"] = None  # MongoDB generará el ID
        result = await db.sessions.insert_one(session_dict)
        session.id = str(result.inserted_id)
        
        logger.info(f"Sesión iniciada: {session.id} - {session_data.class_name}")
        
        return session
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error iniciando sesión: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")

@router.put("/{session_id}/stop")
async def stop_session(session_id: str):
    """
    Finaliza una sesión de monitoreo
    """
    try:
        db = get_database()
        
        # Verificar que la sesión existe y está activa
        session = await db.sessions.find_one({
            "_id": ObjectId(session_id),
            "status": "active"
        })
        
        if not session:
            raise HTTPException(
                status_code=404, 
                detail="Sesión no encontrada o ya finalizada"
            )
        
        # Actualizar sesión
        update_data = {
            "status": SessionStatus.COMPLETED,
            "end_time": datetime.utcnow(),
            "metadata.ended_at": datetime.utcnow()
        }
        
        result = await db.sessions.update_one(
            {"_id": ObjectId(session_id)},
            {"$set": update_data}
        )
        
        if result.modified_count == 0:
            raise HTTPException(status_code=500, detail="No se pudo finalizar la sesión")
        
        # Calcular estadísticas finales
        total_metrics = await db.emotion_metrics.count_documents({"session_id": session_id})
        total_alerts = await db.alerts.count_documents({"session_id": session_id})
        
        logger.info(f"Sesión finalizada: {session_id} - {total_metrics} métricas, {total_alerts} alertas")
        
        return {
            "message": "Sesión finalizada exitosamente",
            "session_id": session_id,
            "total_metrics": total_metrics,
            "total_alerts": total_alerts,
            "end_time": datetime.utcnow()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error finalizando sesión: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")

@router.get("/{session_id}", response_model=SessionSummary)
async def get_session_details(session_id: str):
    """
    Obtiene resumen de una sesión específica
    """
    try:
        from app.services.aggregator import EmotionAggregator
        
        aggregator = EmotionAggregator()
        summary = aggregator.get_session_summary(session_id)
        
        if not summary:
            raise HTTPException(status_code=404, detail="Sesión no encontrada")
        
        return summary
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error obteniendo detalles de sesión: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")

@router.get("/list")
async def list_sessions(
    teacher_id: Optional[str] = None,
    status: Optional[SessionStatus] = None,
    page: int = 1,
    size: int = 20
):
    """
    Lista todas las sesiones con paginación
    """
    try:
        db = get_database()
        
        # Construir filtro
        filter_dict = {}
        if teacher_id:
            filter_dict["teacher_id"] = teacher_id
        if status:
            filter_dict["status"] = status.value
        
        # Calcular offset
        offset = (page - 1) * size
        
        # Obtener sesiones
        sessions = await db.sessions.find(
            filter_dict,
            sort=[("start_time", -1)],
            skip=offset,
            limit=size
        ).to_list(length=size)
        
        # Contar total
        total = await db.sessions.count_documents(filter_dict)
        
        # Convertir ObjectId a string
        for session in sessions:
            session["id"] = str(session["_id"])
            del session["_id"]
        
        return {
            "sessions": sessions,
            "pagination": {
                "page": page,
                "size": size,
                "total": total,
                "pages": (total + size - 1) // size
            }
        }
        
    except Exception as e:
        logger.error(f"Error listando sesiones: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@router.get("/active/{teacher_id}")
async def get_active_session(teacher_id: str):
    """
    Obtiene la sesión activa de un docente
    """
    try:
        db = get_database()
        
        session = await db.sessions.find_one({
            "teacher_id": teacher_id,
            "status": "active"
        })
        
        if not session:
            return {"active_session": None}
        
        session["id"] = str(session["_id"])
        del session["_id"]
        
        return {"active_session": session}
        
    except Exception as e:
        logger.error(f"Error obteniendo sesión activa: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")
