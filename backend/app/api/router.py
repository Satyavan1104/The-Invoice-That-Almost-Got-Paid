from fastapi import APIRouter

from app.api.routes.health import router as health_router
from app.api.routes.invoices import router as invoices_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(invoices_router)
