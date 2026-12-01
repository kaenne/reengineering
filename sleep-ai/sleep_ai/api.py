"""FastAPI application factory with dependency injection and rate limiting."""

import logging
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from sleep_ai import __version__
from sleep_ai.chat_engine import KnowledgeBaseMatcher, LLMChatClient, SleepChatService
from sleep_ai.config import Settings, verify_internal_token
from sleep_ai.predictor import SleepPredictor
from sleep_ai.schemas import ChatRequest, ChatResponse, SleepDataInput, SleepPredictionOutput

logger = logging.getLogger(__name__)


def create_app(
    settings: Optional[Settings] = None,
    predictor: Optional[SleepPredictor] = None,
    chat_service: Optional[SleepChatService] = None,
) -> FastAPI:
    """Create configured SleepAI FastAPI app with injectable ML & chat dependencies."""
    cfg = settings or Settings.from_env()
    pred = predictor or SleepPredictor.from_directory(cfg.base_dir)
    chat_svc = chat_service or SleepChatService(
        kb=KnowledgeBaseMatcher.from_json(cfg.knowledge_base_path),
        llm=LLMChatClient.from_api_key(cfg.anthropic_api_key, cfg.llm_model),
    )

    limiter = Limiter(key_func=get_remote_address)
    application = FastAPI(
        title="SleepAI Prediction API",
        description="Modularized AI microservice for sleep quality, phases, and coaching",
        version=__version__,
    )
    application.state.limiter = limiter
    application.state.settings = cfg
    application.state.predictor = pred
    application.state.chat_service = chat_svc
    application.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    def require_internal_token(
        x_internal_token: Optional[str] = Header(default=None),
    ) -> None:
        if not verify_internal_token(x_internal_token or "", cfg.internal_api_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid internal token",
            )

    @application.get("/")
    def read_root() -> Dict[str, str]:
        return {
            "status": "SleepAI ML Microservice v2 is running!",
            "model": "GradientBoosting MultiOutput",
        }

    @application.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": pred.is_loaded,
            "version": __version__,
        }

    @application.post(
        "/predict",
        response_model=SleepPredictionOutput,
        dependencies=[Depends(require_internal_token)],
    )
    @limiter.limit("60/minute")
    def predict_sleep_quality(
        request: Request, data: SleepDataInput
    ) -> Dict[str, Any]:
        try:
            return pred.predict(data)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post(
        "/chat",
        response_model=ChatResponse,
        dependencies=[Depends(require_internal_token)],
    )
    @limiter.limit("30/minute")
    def chat(request: Request, chat_request: ChatRequest) -> Dict[str, str]:
        reply = chat_svc.respond(
            chat_request.message,
            chat_request.user_context,
            chat_request.history,
        )
        return {"reply": reply}

    return application
