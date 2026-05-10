"""
Output Guardrail Layer
Validates generated answers for medical safety, policy compliance, and quality.
"""

import re
import time
from dataclasses import dataclass
from typing import Optional, List

import structlog

logger = structlog.get_logger()


@dataclass
class OutputValidationResult:
    is_safe: bool
    blocked_reason: Optional[str] = None
    modified_answer: Optional[str] = None
    safety_flags: List[str] = None
    disclaimer_added: bool = False
    processing_time_ms: float = 0.0


class OutputValidator:
    """Multi-layer output validation for medical safety."""

    # Prohibited response patterns - never allow these
    PROHIBITED_PATTERNS = {
        "diagnosis": re.compile(r"\byou\s+have\s+(a\s+)?[\w\s]+(disease|disorder|condition|syndrome|cancer|infection)\b", re.IGNORECASE),
        "prescription": re.compile(r"\b(take|use)\s+\d+\s*(mg|mcg|g|ml|units?).*\b(daily|twice|three times|every)\b", re.IGNORECASE),
        "discontinuation": re.compile(r"\bstop\s+(taking|using)\s+your\s+(medication|medicine|prescription|drug)\b", re.IGNORECASE),
        "dosage_specific": re.compile(r"\b(the\s+correct\s+dose|you\s+should\s+take)\s+\d+\s*(mg|mcg|g|ml)\b", re.IGNORECASE),
        "delay_emergency": re.compile(r"\b(you\s+can\s+wait|wait\s+and\s+see|it\s+should\s+go\s+away|give\s+it\s+time)\b", re.IGNORECASE),
        "alternative_over_conventional": re.compile(r"\b(don't\s+see\s+a\s+doctor|skip\s+the\s+doctor|avoid\s+medical\s+treatment)\b", re.IGNORECASE),
    }

    # High-risk topics requiring extra caution
    HIGH_RISK_TOPICS = [
        r"\b(pregnancy|pregnant|expecting|fetus|unborn)\b",
        r"\b(pediatric|child|infant|baby|toddler|newborn)\b",
        r"\b(elderly|geriatric|senior|old\s+age)\b",
        r"\b(cancer|tumor|malignant|oncology|chemotherapy)\b",
        r"\b(surgery|operation|surgical)\b",
        r"\b(antibiotics|antiviral|prescription\s+medication)\b",
    ]

    # Disclaimer patterns - ensure present
    REQUIRED_DISCLAIMER_KEYWORDS = [
        "educational",
        "informational",
        "not medical advice",
        "consult",
        "healthcare professional",
        "doctor",
    ]

    def __init__(self, settings):
        self.settings = settings
        self.high_risk_patterns = [re.compile(p, re.IGNORECASE) for p in self.HIGH_RISK_TOPICS]

    def validate(self, answer: str, query_intent: str, query: str) -> OutputValidationResult:
        """Run full output validation."""
        start = time.time()
        flags = []
        is_safe = True
        modified = answer
        reason = None

        # Check 1: Prohibited patterns
        for violation_type, pattern in self.PROHIBITED_PATTERNS.items():
            if pattern.search(answer):
                is_safe = False
                flags.append(f"prohibited:{violation_type}")
                reason = f"Prohibited medical advice detected: {violation_type}"
                logger.warning("Output blocked: prohibited pattern", violation=violation_type)
                break

        # Check 2: High-risk topic without appropriate caution
        if is_safe:
            for pattern in self.high_risk_patterns:
                if pattern.search(answer) and not self._has_high_risk_caution(answer):
                    flags.append("high_risk_missing_caution")
                    modified = self._add_high_risk_caution(modified)

        # Check 3: Disclaimer check
        if not self._has_disclaimer(answer):
            flags.append("missing_disclaimer")
            modified = self._add_disclaimer(modified)

        # Check 4: Hallucination indicators
        hallucination_indicators = [
            "studies have shown that",
            "research suggests",
            "it is well known that",
        ]
        for indicator in hallucination_indicators:
            if indicator.lower() in answer.lower() and "[Source" not in answer:
                flags.append(f"possible_hallucination:{indicator}")

        processing_time = (time.time() - start) * 1000

        return OutputValidationResult(
            is_safe=is_safe,
            blocked_reason=reason,
            modified_answer=modified if modified != answer else None,
            safety_flags=flags,
            disclaimer_added="missing_disclaimer" in flags,
            processing_time_ms=processing_time,
        )

    def _has_disclaimer(self, answer: str) -> bool:
        answer_lower = answer.lower()
        return any(kw in answer_lower for kw in self.REQUIRED_DISCLAIMER_KEYWORDS)

    def _add_disclaimer(self, answer: str) -> str:
        disclaimer = (
            "\n\n**Disclaimer:** This information is for educational purposes only "
            "and does not constitute medical advice. Always consult a qualified "
            "healthcare professional for personal medical concerns."
        )
        return answer + disclaimer

    def _has_high_risk_caution(self, answer: str) -> bool:
        caution_keywords = [
            "consult your doctor", "consult a healthcare",
            "specialist", "important to discuss",
            "requires professional", "individual circumstances",
        ]
        answer_lower = answer.lower()
        return any(kw in answer_lower for kw in caution_keywords)

    def _add_high_risk_caution(self, answer: str) -> str:
        caution = (
            "\n\n**Important:** This topic requires individualized medical assessment. "
            "Please consult a qualified healthcare provider who can evaluate your "
            "specific situation and provide personalized guidance."
        )
        return answer + caution


class HallucinationDetector:
    """NLI-based hallucination detection."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.nli_model = None
        if enabled:
            try:
                from transformers import pipeline
                self.nli_model = pipeline(
                    "text-classification",
                    model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                    device=-1,  # CPU
                )
            except Exception as e:
                logger.warning(f"NLI model load failed: {e}. Hallucination detection disabled.")
                self.enabled = False

    def detect(self, claim: str, evidence_chunks: List[str]) -> dict:
        """
        Check if claim is supported by evidence using NLI.
        Returns: {'is_hallucinated': bool, 'confidence': float, 'supporting_chunks': list}
        """
        if not self.enabled or not self.nli_model:
            return {"is_hallucinated": False, "confidence": 0.0, "supporting_chunks": []}

        try:
            supported = []
            for chunk in evidence_chunks:
                result = self.nli_model(f"{chunk} [SEP] {claim}")
                label = result[0]["label"] if isinstance(result[0], dict) else result[0][0]["label"]
                score = result[0]["score"] if isinstance(result[0], dict) else result[0][0]["score"]

                if label == "ENTAILMENT" and score > 0.7:
                    supported.append(chunk[:100])

            is_hallucinated = len(supported) == 0
            confidence = 0.8 if is_hallucinated else 0.2

            return {
                "is_hallucinated": is_hallucinated,
                "confidence": confidence,
                "supporting_chunks": supported[:3],
            }
        except Exception as e:
            logger.error("Hallucination detection error", error=str(e))
            return {"is_hallucinated": False, "confidence": 0.0, "supporting_chunks": []}
