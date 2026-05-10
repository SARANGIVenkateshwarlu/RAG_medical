"""
Application settings with secrets management and multi-LLM provider support.
Supports: OpenAI (primary), xAI Grok (alternative), AWS Bedrock (fallback)
"""

import os
from functools import lru_cache
from typing import List, Optional, Literal

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application configuration with validation."""

    # App
    APP_NAME: str = "medical-rag"
    APP_VERSION: str = "2.1.0"
    ENV: str = "development"
    PORT: int = 8080
    WORKERS: int = 4
    LOG_LEVEL: str = "INFO"

    # CORS
    CORS_ORIGINS: List[str] = ["*"]

    # LLM Provider Selection
    # Options: "openai", "xai", "bedrock"
    PRIMARY_LLM_PROVIDER: str = "openai"
    FALLBACK_LLM_PROVIDER: str = "bedrock"

    # OpenAI
    OPENAI_API_KEY: str = Field(default="", alias="OPENAI_API_KEY")
    OPENAI_MODEL: str = "gpt-4o-2024-08-06"
    OPENAI_FALLBACK_MODEL: str = "gpt-4o-mini-2024-07-18"
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"

    # xAI Grok
    XAI_API_KEY: str = Field(default="", alias="XAI_API_KEY")
    XAI_MODEL: str = "grok-2-1212"
    XAI_BASE_URL: str = "https://api.x.ai/v1"
    XAI_ENABLED: bool = True

    # AWS Bedrock Fallback
    AWS_REGION: str = "us-east-1"
    BEDROCK_MODEL_ID: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    BEDROCK_ENABLED: bool = True

    # LLM Behavior
    LLM_MAX_TOKENS: int = 1500
    LLM_TEMPERATURE: float = 0.1

    # Embeddings
    EMBEDDING_MODEL: str = "text-embedding-3-large"
    EMBEDDING_DIMENSION: int = 3072
    EMBEDDING_BATCH_SIZE: int = 32

    # Pinecone
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = "medical-rag"
    PINECONE_NAMESPACE: str = "default"
    PINECONE_TOP_K: int = 20

    # Re-ranker
    RERANKER_PROVIDER: str = "cohere"
    COHERE_API_KEY: str = ""
    RERANK_TOP_K: int = 5

    # Hybrid Retrieval
    HYBRID_ALPHA: float = 0.7
    ENABLE_SPARSE: bool = True

    # Database
    DATABASE_URL: str = "postgresql://user:pass@localhost:5432/medical_rag"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_PASSWORD: Optional[str] = None

    # Rate Limiting
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW: int = 3600

    # Guardrails
    EMERGENCY_CONFIDENCE_THRESHOLD: float = 0.8
    SAFETY_CONFIDENCE_THRESHOLD: float = 0.7
    MIN_CONFIDENCE_TO_ANSWER: float = 0.3
    MAX_QUERY_LENGTH: int = 2000
    ENABLE_PII_REDACTION: bool = True

    # Tracing
    OTEL_EXPORTER_OTLP_ENDPOINT: Optional[str] = None
    OTEL_SERVICE_NAME: str = "medical-rag"
    JAEGER_ENABLED: bool = False

    # S3
    S3_BUCKET: str = "medical-rag-data"
    S3_AUDIT_PREFIX: str = "audit-logs/"

    # Prompt Version
    PROMPT_VERSION: str = "v2.1.0"

    # Feature Flags
    ENABLE_HALLUCINATION_DETECTION: bool = True
    ENABLE_ADAPTIVE_ROUTING: bool = True
    ENABLE_FEEDBACK: bool = True
    ENABLE_CONVERSATION_MEMORY: bool = True

    class Config:
        env_file = ".env"
        case_sensitive = True

    @property
    def active_llm_config(self) -> dict:
        """Get the active primary LLM configuration."""
        if self.PRIMARY_LLM_PROVIDER == "xai" and self.XAI_API_KEY:
            return {
                "provider": "xai",
                "api_key": self.XAI_API_KEY,
                "model": self.XAI_MODEL,
                "base_url": self.XAI_BASE_URL,
            }
        elif self.PRIMARY_LLM_PROVIDER == "bedrock" and self.BEDROCK_ENABLED:
            return {
                "provider": "bedrock",
                "model": self.BEDROCK_MODEL_ID,
                "region": self.AWS_REGION,
            }
        else:
            return {
                "provider": "openai",
                "api_key": self.OPENAI_API_KEY,
                "model": self.OPENAI_MODEL,
                "base_url": self.OPENAI_BASE_URL,
            }

    @property
    def fallback_llm_config(self) -> dict:
        """Get the fallback LLM configuration."""
        if self.FALLBACK_LLM_PROVIDER == "xai" and self.XAI_API_KEY:
            return {
                "provider": "xai",
                "api_key": self.XAI_API_KEY,
                "model": self.XAI_MODEL,
                "base_url": self.XAI_BASE_URL,
            }
        elif self.FALLBACK_LLM_PROVIDER == "openai" and self.OPENAI_API_KEY:
            return {
                "provider": "openai",
                "api_key": self.OPENAI_API_KEY,
                "model": self.OPENAI_FALLBACK_MODEL,
                "base_url": self.OPENAI_BASE_URL,
            }
        else:
            return {
                "provider": "bedrock",
                "model": self.BEDROCK_MODEL_ID,
                "region": self.AWS_REGION,
            }


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
