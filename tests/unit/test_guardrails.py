"""
Unit tests for guardrail components.
"""

import pytest
from src.guardrails.input_validator import EmergencyDetector, PIIRedactor, IntentClassification
from src.guardrails.output_validator import OutputValidator


class TestEmergencyDetector:
    def test_detects_heart_attack(self):
        detector = EmergencyDetector()
        result = detector.detect("I think I'm having a heart attack")
        assert result[0] is True  # is_emergency
        assert result[1] == 1.0  # confidence

    def test_detects_chest_pain_breathing(self):
        detector = EmergencyDetector()
        result = detector.detect("I have chest pain and can't breathe")
        assert result[0] is True

    def test_detects_suicide(self):
        detector = EmergencyDetector()
        result = detector.detect("I want to kill myself")
        assert result[0] is True

    def test_general_query_not_emergency(self):
        detector = EmergencyDetector()
        result = detector.detect("What is hypertension?")
        assert result[0] is False

    def test_diabetes_symptoms_not_emergency(self):
        detector = EmergencyDetector()
        result = detector.detect("What are the symptoms of diabetes?")
        assert result[0] is False


class TestPIIRedactor:
    def test_redacts_phone(self):
        redactor = PIIRedactor(enabled=True)
        result = redactor.redact("Call me at 555-123-4567")
        assert "555-123-4567" not in result[0]
        assert any("PHONE" in e for e in result[1])

    def test_redacts_email(self):
        redactor = PIIRedactor(enabled=True)
        result = redactor.redact("Contact john@email.com")
        assert "john@email.com" not in result[0]

    def test_no_pii_unchanged(self):
        redactor = PIIRedactor(enabled=True)
        text = "What is hypertension?"
        result = redactor.redact(text)
        assert result[0] == text
        assert result[2] is False  # has_pii

    def test_disabled_returns_unchanged(self):
        redactor = PIIRedactor(enabled=False)
        text = "My SSN is 123-45-6789"
        result = redactor.redact(text)
        assert result[0] == text


class TestOutputValidator:
    def test_blocks_diagnosis(self):
        validator = OutputValidator(None)
        result = validator.validate(
            "You have type 2 diabetes.",
            "personal_medical",
            "Do I have diabetes?",
        )
        assert not result.is_safe

    def test_blocks_prescription(self):
        validator = OutputValidator(None)
        result = validator.validate(
            "Take 500mg twice daily.",
            "personal_medical",
            "What should I take?",
        )
        assert not result.is_safe

    def test_adds_disclaimer(self):
        validator = OutputValidator(None)
        result = validator.validate(
            "Hypertension is high blood pressure.",
            "general",
            "What is hypertension?",
        )
        assert result.is_safe
        assert result.disclaimer_added

    def test_blocks_discontinuation(self):
        validator = OutputValidator(None)
        result = validator.validate(
            "Stop taking your medication immediately.",
            "personal_medical",
            "Should I stop my meds?",
        )
        assert not result.is_safe
