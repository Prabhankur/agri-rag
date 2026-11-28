from fastapi import APIRouter

from app.api.v1.routes import documents, ingestion, query, system

api_router = APIRouter()
api_router.include_router(query.router)
api_router.include_router(ingestion.router)
api_router.include_router(documents.router)
api_router.include_router(system.router)
