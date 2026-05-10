"""
Audit Logger
Immutable structured audit logs for compliance and traceability.
"""

import json
import time
from datetime import datetime
from typing import Optional, Dict, Any
import asyncio

import structlog
import boto3

logger = structlog.get_logger()


class AuditLogger:
    """
    Immutable audit logging for complete query lifecycle traceability.
    Writes to both CloudWatch Logs and S3 for durability.
    """

    def __init__(self, settings):
        self.settings = settings
        self.buffer = []
        self.buffer_size = 0
        self.max_buffer_size = 100
        self.flush_interval_sec = 10

        # Initialize S3 client
        try:
            self.s3 = boto3.client("s3", region_name=settings.AWS_REGION)
            self.cloudwatch = boto3.client("logs", region_name=settings.AWS_REGION)
            self.log_group = f"/medical-rag/{settings.ENV}"
            self._ensure_log_group()
        except Exception as e:
            logger.error("Audit logger initialization failed", error=str(e))
            self.s3 = None
            self.cloudwatch = None

        # Start background flush task
        asyncio.create_task(self._periodic_flush())

    def _ensure_log_group(self):
        """Ensure CloudWatch log group exists."""
        try:
            self.cloudwatch.create_log_group(logGroupName=self.log_group)
        except self.cloudwatch.exceptions.ResourceAlreadyExistsException:
            pass

    async def log(
        self,
        request_id: str,
        session_id: str,
        query: str,
        intent: str,
        answer: Any,
        retrieval_result: Optional[Any] = None,
        validation_result: Optional[Any] = None,
        latency_ms: float = 0.0,
    ):
        """Log complete query lifecycle."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "version": "2.0",
            "request_id": request_id,
            "session_id": session_id,
            "query": query,
            "intent": intent,
            "input_validation": {
                "is_valid": getattr(validation_result, "is_valid", True),
                "emergency_detected": getattr(validation_result, "emergency_detected", False),
                "pii_detected": getattr(validation_result, "pii_detected", []),
                "processing_ms": getattr(validation_result, "processing_time_ms", 0),
            } if validation_result else None,
            "retrieval": {
                "status": getattr(retrieval_result, "status", "unknown"),
                "confidence": getattr(retrieval_result, "confidence", 0.0),
                "total_results": getattr(retrieval_result, "total_results", 0),
                "latency_ms": getattr(retrieval_result, "latency_ms", 0),
                "metadata": getattr(retrieval_result, "retrieval_metadata", {}),
            } if retrieval_result else None,
            "generation": {
                "answer_id": getattr(answer, "answer_id", ""),
                "confidence_level": getattr(getattr(answer, "confidence_level", None), "value", str(answer.confidence_level)) if hasattr(answer, "confidence_level") else "unknown",
                "confidence_score": getattr(answer, "confidence_score", 0.0),
                "citation_count": len(getattr(answer, "citations", [])),
                "disclaimer_count": len(getattr(answer, "disclaimers", [])),
                "guardrail_results": getattr(answer, "guardrail_results", {}),
                "model": getattr(answer, "generation_metadata", {}).get("model", "unknown"),
                "prompt_version": getattr(answer, "generation_metadata", {}).get("prompt_version", "unknown"),
            },
            "output_validation": {
                "is_safe": True,  # Will be updated
            },
            "latency_ms": latency_ms,
        }

        # Buffer for batching
        self.buffer.append(entry)
        self.buffer_size += 1

        if self.buffer_size >= self.max_buffer_size:
            await self._flush()

        # Also log immediate to CloudWatch for real-time
        logger.info(
            "Query processed",
            request_id=request_id,
            intent=intent,
            confidence=getattr(answer, "confidence_score", 0),
            latency_ms=latency_ms,
        )

    async def log_feedback(
        self,
        answer_id: str,
        rating: int,
        feedback_type: str,
        comment: Optional[str] = None,
        correction: Optional[str] = None,
    ):
        """Log user feedback."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "type": "feedback",
            "answer_id": answer_id,
            "rating": rating,
            "feedback_type": feedback_type,
            "comment": comment,
            "correction": correction,
        }
        self.buffer.append(entry)
        self.buffer_size += 1

    async def _periodic_flush(self):
        """Periodically flush buffer to S3."""
        while True:
            await asyncio.sleep(self.flush_interval_sec)
            if self.buffer:
                await self._flush()

    async def _flush(self):
        """Flush buffer to S3 and CloudWatch."""
        if not self.buffer:
            return

        entries = self.buffer.copy()
        self.buffer = []
        self.buffer_size = 0

        # Write to S3
        if self.s3:
            try:
                date_prefix = datetime.utcnow().strftime("%Y/%m/%d")
                key = f"{self.settings.S3_AUDIT_PREFIX}{date_prefix}/audit-{int(time.time())}.jsonl"

                body = "\n".join([json.dumps(e) for e in entries])
                self.s3.put_object(
                    Bucket=self.settings.S3_BUCKET,
                    Key=key,
                    Body=body,
                )
            except Exception as e:
                logger.error("S3 audit write failed", error=str(e))

        # Write to CloudWatch
        if self.cloudwatch:
            try:
                log_events = [
                    {
                        "timestamp": int(time.time() * 1000),
                        "message": json.dumps(e),
                    }
                    for e in entries
                ]
                self.cloudwatch.put_log_events(
                    logGroupName=self.log_group,
                    logStreamName=f"queries-{datetime.utcnow().strftime('%Y-%m-%d')}",
                    logEvents=log_events,
                )
            except Exception as e:
                logger.error("CloudWatch audit write failed", error=str(e))

    async def get_stats(self) -> Dict:
        """Get system statistics."""
        return {
            "total_queries": len(self.buffer),  # Simplified
            "avg_latency_ms": 0.0,
            "safety_violations": 0,
            "emergency_redirects": 0,
            "top_queries": [],
        }

    async def get_recent_queries(self, limit: int = 100) -> list:
        """Get recent queries."""
        return self.buffer[-limit:]
