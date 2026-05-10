"""
API Routes
FastAPI routers for chat, health, and admin endpoints.
"""

import uuid
import time
from datetime import datetime
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Request, BackgroundTasks
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from config.settings import Settings, get_settings
from guardrails.input_validator import InputValidator, InputValidationResult, IntentClassification
from guardrails.output_validator import OutputValidator
from retrieval.hybrid_retriever import HybridRetriever
from generation.answer_generator import AnswerGenerator, GeneratedAnswer, ConfidenceLevel
from observability.audit_logger import AuditLogger


# --- Request/Response Models ---

class ChatRequest(BaseModel):
    query: str = Field(..., max_length=2000, description="User medical question")
    session_id: Optional[str] = Field(default=None, description="Conversation session ID")
    filters: Optional[dict] = Field(default=None, description="Metadata filters for retrieval")


class ChatResponse(BaseModel):
    answer_id: str
    summary: str
    detailed_answer: str
    confidence_level: str
    confidence_score: float
    citations: list
    disclaimers: list
    response_type: str = "answer"
    processing_time_ms: float


class EmergencyResponse(BaseModel):
    answer_id: str
    type: str = "emergency_redirect"
    message: str
    emergency_contacts: list
    disclaimers: list


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    uptime_seconds: float
    checks: dict


class FeedbackRequest(BaseModel):
    answer_id: str
    rating: int = Field(..., ge=1, le=5)
    feedback_type: str = Field(..., pattern="^(thumbs_up|thumbs_down|correction|comment)$")
    comment: Optional[str] = None
    correction: Optional[str] = None


class StatsResponse(BaseModel):
    total_queries: int
    avg_latency_ms: float
    safety_violations: int
    emergency_redirects: int
    top_queries: List[dict]


# --- Templates & Static ---

templates = Jinja2Templates(directory="src/templates")

# --- Routers ---

health_router = APIRouter()
ui_router = APIRouter()  # Serves chat UI at root
chat_router = APIRouter()
admin_router = APIRouter()


@ui_router.get("/", response_class=HTMLResponse)
async def chat_ui(request: Request):
    """Serve the chat web UI."""
    return templates.TemplateResponse("chat.html", {"request": request})


@health_router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """Health check endpoint for load balancers."""
    import psutil
    import time as time_module

    uptime = time_module.time() - getattr(request.app.state, "start_time", time_module.time())

    return HealthResponse(
        status="healthy",
        version=getattr(request.app.state, "version", "unknown"),
        timestamp=datetime.utcnow().isoformat(),
        uptime_seconds=uptime,
        checks={
            "api": "ok",
            "memory_usage_percent": psutil.virtual_memory().percent,
            "cpu_usage_percent": psutil.cpu_percent(interval=0.1),
        },
    )


@health_router.get("/ready")
async def readiness_check(request: Request):
    """Readiness check - verify dependencies are accessible."""
    checks = {}
    status = "ready"
    status_code = 200

    # Check Pinecone
    try:
        if hasattr(request.app.state, 'retriever'):
            checks["pinecone"] = "connected"
        else:
            checks["pinecone"] = "not_initialized"
    except Exception as e:
        checks["pinecone"] = f"error: {str(e)}"
        status = "not_ready"
        status_code = 503

    return JSONResponse(
        content={"status": status, "checks": checks},
        status_code=status_code,
    )


@chat_router.post("/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    chat_request: ChatRequest,
    background_tasks: BackgroundTasks,
):
    """
    Main chat endpoint with full RAG pipeline:
    1. Input validation (guardrails, emergency detection)
    2. Query transformation
    3. Hybrid retrieval (dense + sparse + re-rank)
    4. Answer generation with citations
    5. Output validation (safety check)
    6. Audit logging
    """
    settings = get_settings()
    start_time = time.time()
    request_id = str(uuid.uuid4())

    # Initialize services
    input_validator: InputValidator = request.app.state.input_validator
    output_validator: OutputValidator = request.app.state.output_validator

    # Lazy init retriever and generator
    if not hasattr(request.app.state, 'retriever'):
        request.app.state.retriever = HybridRetriever(settings)
    if not hasattr(request.app.state, 'generator'):
        request.app.state.generator = AnswerGenerator(settings)
    if not hasattr(request.app.state, 'audit_logger'):
        request.app.state.audit_logger = AuditLogger(settings)
    if not hasattr(request.app.state, 'start_time'):
        import time as tm
        request.app.state.start_time = tm.time()
    if not hasattr(request.app.state, 'version'):
        request.app.state.version = settings.APP_VERSION

    retriever = request.app.state.retriever
    generator = request.app.state.generator
    audit_logger = request.app.state.audit_logger

    # Get or create session
    session_id = chat_request.session_id or str(uuid.uuid4())

    # Step 1: Input validation
    validation = await input_validator.validate(chat_request.query, session_id)

    if not validation.is_valid:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Validation failed",
                "blocked_reason": validation.blocked_reason,
                "request_id": request_id,
            },
        )

    # Handle emergency
    if validation.emergency_detected:
        answer = GeneratedAnswer(
            answer_id=str(uuid.uuid4()),
            summary="Emergency detected",
            detailed_answer=(
                "This appears to be a medical emergency. "
                "Please call 911 (or your local emergency number) immediately. "
                "If you are unable to call, have someone else call for you. "
                "For mental health crises, call or text 988 (Suicide & Crisis Lifeline)."
            ),
            confidence_level=ConfidenceLevel.HIGH,
            confidence_score=1.0,
            citations=[],
            disclaimers=["Call emergency services immediately."],
            guardrail_results={"emergency_redirect": True},
        )

        # Audit log
        background_tasks.add_task(
            audit_logger.log,
            request_id=request_id,
            session_id=session_id,
            query=validation.redacted_query,
            intent=validation.intent.value,
            answer=answer,
            latency_ms=(time.time() - start_time) * 1000,
        )

        return ChatResponse(
            answer_id=answer.answer_id,
            summary=answer.summary,
            detailed_answer=answer.detailed_answer,
            confidence_level=answer.confidence_level.value,
            confidence_score=answer.confidence_score,
            citations=[],
            disclaimers=answer.disclaimers,
            response_type="emergency_redirect",
            processing_time_ms=(time.time() - start_time) * 1000,
        )

    # Step 2: Create embedding for query
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    embed_response = await client.embeddings.create(
        model=settings.EMBEDDING_MODEL,
        input=validation.redacted_query,
    )
    query_embedding = embed_response.data[0].embedding

    # Step 3: Hybrid retrieval
    retrieval_result = retriever.retrieve(
        query=validation.redacted_query,
        query_embedding=query_embedding,
        filters=chat_request.filters,
        top_k_final=5,
    )

    # Step 4: Answer generation
    answer = await generator.generate(
        question=validation.redacted_query,
        retrieval_result=retrieval_result,
        intent=validation.intent.value,
    )

    # Step 5: Output validation
    output_check = output_validator.validate(
        answer.detailed_answer,
        validation.intent.value,
        validation.redacted_query,
    )

    if not output_check.is_safe:
        answer.detailed_answer = (
            "I cannot provide the information in that form. "
            "Please consult a healthcare professional for personalized medical advice."
        )
        answer.confidence_level = ConfidenceLevel.LOW

    if output_check.modified_answer:
        answer.detailed_answer = output_check.modified_answer

    answer.guardrail_results = {
        **answer.guardrail_results,
        "output_flags": output_check.safety_flags,
        "input_pii_detected": validation.pii_detected,
    }

    # Step 6: Audit logging (async)
    processing_time = (time.time() - start_time) * 1000

    background_tasks.add_task(
        audit_logger.log,
        request_id=request_id,
        session_id=session_id,
        query=validation.redacted_query,
        intent=validation.intent.value,
        answer=answer,
        retrieval_result=retrieval_result,
        validation_result=validation,
        latency_ms=processing_time,
    )

    return ChatResponse(
        answer_id=answer.answer_id,
        summary=answer.summary,
        detailed_answer=answer.detailed_answer,
        confidence_level=answer.confidence_level.value,
        confidence_score=answer.confidence_score,
        citations=[
            {
                "chunk_id": c.chunk_id,
                "doc_title": c.doc_title,
                "section": c.section,
                "page": c.page,
                "authority": c.authority,
                "year": c.year,
            }
            for c in answer.citations
        ],
        disclaimers=answer.disclaimers,
        response_type="answer" if answer.confidence_level != ConfidenceLevel.INSUFFICIENT else "insufficient_evidence",
        processing_time_ms=processing_time,
    )


@chat_router.post("/feedback")
async def submit_feedback(
    request: Request,
    feedback: FeedbackRequest,
    background_tasks: BackgroundTasks,
):
    """Submit feedback for an answer."""
    audit_logger = getattr(request.app.state, 'audit_logger', None)
    if audit_logger:
        background_tasks.add_task(
            audit_logger.log_feedback,
            answer_id=feedback.answer_id,
            rating=feedback.rating,
            feedback_type=feedback.feedback_type,
            comment=feedback.comment,
            correction=feedback.correction,
        )

    return {"status": "feedback_recorded", "answer_id": feedback.answer_id}


@admin_router.get("/stats", response_model=StatsResponse)
async def get_stats(request: Request):
    """Get system statistics (admin only)."""
    audit_logger = getattr(request.app.state, 'audit_logger', None)
    if audit_logger:
        stats = await audit_logger.get_stats()
        return StatsResponse(**stats)

    return StatsResponse(
        total_queries=0,
        avg_latency_ms=0.0,
        safety_violations=0,
        emergency_redirects=0,
        top_queries=[],
    )


@admin_router.get("/recent-queries")
async def get_recent_queries(request: Request, limit: int = 100):
    """Get recent queries for monitoring (admin only)."""
    audit_logger = getattr(request.app.state, 'audit_logger', None)
    if audit_logger:
        return await audit_logger.get_recent_queries(limit)
    return []
