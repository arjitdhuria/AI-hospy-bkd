"""AI-Health System backend.

Start (from the backend folder):  uvicorn app.main:app --reload
API docs:                          http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.ml_service import model_service
from app.ai.rag import kb
from app.routers import assistant, auth, doctors, emergency, me, system
from app.seed import init_db

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    model_service.load()
    kb.load()
    from app import ambulance, geo
    from app.ai import agent, files
    from app.ai.llm import llm
    from app.otp import config_problem
    otp_problem = config_problem()
    otp_line = settings.otp_mode + (f"  <-- WARNING: {otp_problem}" if otp_problem else "")
    if settings.otp_mode == "brevo_email" and not otp_problem:
        otp_line += f" (from {settings.brevo_sender_email})"
    print(f"\n  {settings.app_name} is running ->  http://localhost:8000"
          f"\n  API documentation          ->  http://localhost:8000/docs"
          f"\n  OTP mode: {otp_line}"
          f"\n  AI assistant: graph={agent.engine_name()}, LLM={llm.model_name}, "
          f"OCR={'tesseract' if files.tesseract_available() else 'not installed'}"
          f"\n  Maps: {geo.provider()}, ambulance: {ambulance.MODE}\n", flush=True)
    yield


app = FastAPI(
    title="AI-Health System API",
    version=settings.app_version,
    description="Module 01: OTP authentication, onboarding, doctor availability, ML symptom check. "
                "Module 02: AI assistant (3-stage triage, follow-up questions, RAG), TXT/PDF/JPEG report "
                "reading with OCR and PII masking, patient history. Module 03: emergency workflow, nearby "
                "hospitals and doctors, SOS and ambulance tracking.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


for r in (auth.router, me.router, doctors.router, system.router, assistant.router, emergency.router):
    app.include_router(r)


@app.exception_handler(404)
async def not_found(request: Request, exc):
    if request.url.path.startswith("/api/"):
        detail = getattr(exc, "detail", "Not found")
        return JSONResponse({"detail": detail}, status_code=404)
    index = STATIC_DIR / "index.html"
    if index.exists():  # single-page app: let the frontend router handle the path
        return FileResponse(index)
    return JSONResponse({"detail": "Frontend not built. Run 'npm run build' in frontend/."}, status_code=404)


if (STATIC_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    page = STATIC_DIR / "index.html"
    if page.exists():
        return FileResponse(page)
    return {"message": "AI-Health API is running. Open /docs for the API."}


@app.get("/{filename}", include_in_schema=False)
def root_files(filename: str):
    path = (STATIC_DIR / filename).resolve()
    if path.parent == STATIC_DIR.resolve() and path.is_file():
        return FileResponse(path)
    index_page = STATIC_DIR / "index.html"
    return FileResponse(index_page) if index_page.exists() else JSONResponse({"detail": "Not found"}, 404)
