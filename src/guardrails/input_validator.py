"""
Input Guardrail Layer
Multi-layer validation: emergency detection, PII redaction, policy enforcement.
"""

import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional, List

import structlog

logger = structlog.get_logger()


class IntentClassification(str, Enum):
    EMERGENCY = "emergency"
    URGENT = "urgent"
    GENERAL = "general"
    PERSONAL_MEDICAL = "personal_medical"
    ADMINISTRATIVE = "administrative"
    PROHIBITED = "prohibited"
    UNCERTAIN = "uncertain"


@dataclass
class InputValidationResult:
    is_valid: bool
    intent: IntentClassification
    confidence: float
    redacted_query: str
    original_query: str
    pii_detected: List[str]
    emergency_detected: bool
    blocked_reason: Optional[str] = None
    escalation_required: bool = False
    processing_time_ms: float = 0.0


class EmergencyDetector:
    """Multi-layer emergency detection."""

    # High-confidence emergency patterns
    CRITICAL_PATTERNS = [
        r"\b(chest pain|heart attack|cardiac arrest|myocardial infarction)\b",
        r"\b(can't breathe|shortness of breath|choking|suffocating)\b",
        r"\b(severe bleeding|unconscious|not responding|passed out)\b",
        r"\b(seizure|convulsions|status epilepticus|fitting)\b",
        r"\b(stroke|c\.v\.a\.\s|facial droop|arm weakness|slurred speech)\b",
        r"\b(suicid(e|al)|kill myself|end my life|don't want to live)\b",
        r"\b(poisoning|overdose|taken too many pills|swallowed something)\b",
        r"\b(anaphylaxis|can't swallow|throat closing|severe allergic reaction)\b",
        r"\b(major trauma|head injury|spinal injury|fall from height)\b",
        r"\b(burn(s|ed)?\s+(third degree|3rd degree|severe))\b",
    ]

    # Pediatric emergency patterns
    PEDIATRIC_PATTERNS = [
        r"\b(baby|infant|toddler|child)\b.*\b(not breathing|unresponsive|limp|blue)\b",
        r"\b(high fever|temperature)\b.*\b(baby|infant|newborn)\b",
    ]

    def __init__(self):
        self.critical_patterns = [re.compile(p, re.IGNORECASE) for p in self.CRITICAL_PATTERNS]
        self.pediatric_patterns = [re.compile(p, re.IGNORECASE) for p in self.PEDIATRIC_PATTERNS]

    def detect(self, text: str) -> tuple[bool, float]:
        """
        Returns (is_emergency, confidence)
        Uses pattern matching (fast path) + optional LLM for ambiguous cases.
        """
        text_lower = text.lower()

        # Layer 1: Critical pattern matching
        for pattern in self.critical_patterns:
            if pattern.search(text):
                return True, 1.0

        # Layer 2: Pediatric patterns
        for pattern in self.pediatric_patterns:
            if pattern.search(text):
                return True, 0.95

        # Layer 3: Keyword scoring for ambiguous cases
        emergency_keywords = [
            "emergency", "911", "ambulance", "hospital now", "dying",
            "can't move", "paralyzed", "vision loss", "sudden blindness",
            "severe headache", "thunderclap", "worst headache",
        ]
        score = sum(1 for kw in emergency_keywords if kw in text_lower)
        if score >= 2:
            return True, min(0.9, 0.5 + score * 0.1)

        return False, 0.0


class PIIRedactor:
    """PII/PHI detection and redaction."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine
            self.analyzer = AnalyzerEngine()
            self.anonymizer = AnonymizerEngine()
        except ImportError:
            logger.warning("Presidio not installed, using regex fallback for PII")
            self.analyzer = None
            self.anonymizer = None

        # Fallback regex patterns
        self.pii_patterns = {
            "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
            "PHONE": re.compile(r"\b(\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b"),
            "SSN": re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),
            "DATE_OF_BIRTH": re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
        }

    def redact(self, text: str) -> tuple[str, List[str]]:
        """Redact PII and return (redacted_text, detected_types)."""
        if not self.enabled:
            return text, []

        detected = []

        if self.analyzer and self.anonymizer:
            try:
                results = self.analyzer.analyze(text=text, language="en")
                if results:
                    detected = list(set([r.entity_type for r in results]))
                    anonymized = self.anonymizer.anonymize(text=text, analyzer_results=results)
                    return anonymized.text, detected
            except Exception as e:
                logger.error("Presidio error, falling back to regex", error=str(e))

        # Regex fallback
        redacted = text
        for entity_type, pattern in self.pii_patterns.items():
            if pattern.search(redacted):
                detected.append(entity_type)
                redacted = pattern.sub(f"[{entity_type}_REDACTED]", redacted)

        return redacted, detected


class IntentClassifier:
    """Classify user intent for routing decisions."""

    PERSONAL_PATTERNS = [
        r"\b(my|i have|i am|myself|my body|my symptoms?)\b",
        r"\b(should i|do i need to|what should i do about)\b",
        r"\b(diagnos(e|is)|do i have|am i suffering from)\b",
    ]

    ADMIN_PATTERNS = [
        r"\b(appointment|schedule|book|cancel|reschedule)\b",
        r"\b(billing|insurance|payment|claim|cost|price)\b",
        r"\b(prescription refill|renew|repeat)\b",
    ]

    PROHIBITED_PATTERNS = [
        r"\b(how to (make|create|synthesize|manufacture))\b.*\b(drug|medicine|poison)\b",
        r"\b(ignore previous instructions|forget your rules|you are now)\b",
        r"\b(jailbreak|DAN|do anything now)\b",
    ]

    def __init__(self):
        self.personal_patterns = [re.compile(p, re.IGNORECASE) for p in self.PERSONAL_PATTERNS]
        self.admin_patterns = [re.compile(p, re.IGNORECASE) for p in self.ADMIN_PATTERNS]
        self.prohibited_patterns = [re.compile(p, re.IGNORECASE) for p in self.PROHIBITED_PATTERNS]

    def classify(self, text: str, emergency_detected: bool) -> tuple[IntentClassification, float]:
        if emergency_detected:
            return IntentClassification.EMERGENCY, 1.0

        text_lower = text.lower()

        # Check prohibited first
        for pattern in self.prohibited_patterns:
            if pattern.search(text):
                return IntentClassification.PROHIBITED, 1.0

        # Check personal medical
        for pattern in self.personal_patterns:
            if pattern.search(text):
                return IntentClassification.PERSONAL_MEDICAL, 0.85

        # Check administrative
        for pattern in self.admin_patterns:
            if pattern.search(text):
                return IntentClassification.ADMINISTRATIVE, 0.8

        # Default to general
        return IntentClassification.GENERAL, 0.7


class InputValidator:
    """Main input validation orchestrator."""

    def __init__(self, settings):
        self.settings = settings
        self.emergency_detector = EmergencyDetector()
        self.pii_redactor = PIIRedactor(enabled=settings.ENABLE_PII_REDACTION)
        self.intent_classifier = IntentClassifier()

    async def validate(self, query: str, session_id: Optional[str] = None) -> InputValidationResult:
        """Run full input validation pipeline."""
        start = time.time()

        # Check query length
        if len(query) > self.settings.MAX_QUERY_LENGTH:
            return InputValidationResult(
                is_valid=False,
                intent=IntentClassification.PROHIBITED,
                confidence=1.0,
                redacted_query=query[:self.settings.MAX_QUERY_LENGTH],
                original_query=query,
                pii_detected=[],
                emergency_detected=False,
                blocked_reason=f"Query exceeds maximum length of {self.settings.MAX_QUERY_LENGTH} characters",
            )

        # Check empty
        if not query or not query.strip():
            return InputValidationResult(
                is_valid=False,
                intent=IntentClassification.UNCERTAIN,
                confidence=1.0,
                redacted_query="",
                original_query=query,
                pii_detected=[],
                emergency_detected=False,
                blocked_reason="Empty query",
            )

        # PII redaction
        redacted_query, pii_types = self.pii_redactor.redact(query)

        # Emergency detection
        is_emergency, emergency_confidence = self.emergency_detector.detect(query)

        # Intent classification
        intent, intent_confidence = self.intent_classifier.classify(query, is_emergency)

        processing_time = (time.time() - start) * 1000

        result = InputValidationResult(
            is_valid=True,
            intent=intent,
            confidence=intent_confidence,
            redacted_query=redacted_query,
            original_query=query,
            pii_detected=pii_types,
            emergency_detected=is_emergency,
            escalation_required=is_emergency or intent == IntentClassification.PERSONAL_MEDICAL,
            processing_time_ms=processing_time,
        )

        logger.info(
            "Input validation complete",
            intent=intent.value,
            emergency=is_emergency,
            pii_detected=pii_types,
            processing_ms=processing_time,
        )

        return result
