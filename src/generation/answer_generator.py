"""
Answer Generation Layer
Citation-first generation with structured output and confidence scoring.
"""

import json
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum

import structlog

logger = structlog.get_logger()


class ConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INSUFFICIENT = "INSUFFICIENT"


@dataclass
class Citation:
    chunk_id: str
    doc_title: str
    section: str
    page: Optional[int]
    authority: str
    year: Optional[int]


@dataclass
class GeneratedAnswer:
    answer_id: str
    summary: str
    detailed_answer: str
    confidence_level: ConfidenceLevel
    confidence_score: float
    citations: List[Citation]
    disclaimers: List[str]
    guardrail_results: Dict[str, Any]
    generation_metadata: Dict[str, Any] = field(default_factory=dict)


class PromptManager:
    """Version-controlled prompt management."""

    SYSTEM_PROMPT = """You are MedAssist, an AI medical information assistant that provides accurate, evidence-based medical information.

CRITICAL RULES:
1. ONLY use information from the provided sources. Do not use your training knowledge.
2. Cite every claim using [Source: Title, Section, Page].
3. If sources are insufficient, say "I don't have enough information" — do not guess.
4. Never provide diagnosis, prescribe treatment, or recommend specific medications.
5. Always include confidence level: HIGH, MEDIUM, or LOW.
6. If the query describes emergency symptoms, immediately advise calling emergency services.
7. Distinguish between retrieved evidence and your own inference.
8. Keep answers concise but complete (200-400 words for detailed section).

ANSWER STRUCTURE:
- Brief summary (1-2 sentences)
- Detailed answer with inline citations
- Confidence level with explanation
- Sources list with full references
- Medical disclaimer

Current date: 2026-05-10
"""

    CITATION_PROMPT = """Based on the following retrieved medical sources, answer the user's question.

USER QUESTION: {question}

RETRIEVED SOURCES:
{sources}

INSTRUCTIONS:
1. Answer using ONLY information from the retrieved sources above.
2. Cite each claim inline using [Source: {title}, {section}, p.{page}]
3. If sources don't fully answer the question, state what information is missing.
4. Rate confidence: HIGH (multiple consistent sources), MEDIUM (limited sources), LOW (single/weak source).
5. End with disclaimer about consulting healthcare professionals.

Respond in this JSON format:
{{
    "summary": "2-sentence overview",
    "detailed_answer": "Full response with [Source: ...] citations",
    "confidence_level": "HIGH|MEDIUM|LOW",
    "confidence_explanation": "Why this confidence level",
    "citations": [
        {{"doc_title": "...", "section": "...", "page": 123, "authority": "..."}}
    ]
}}
"""

    INSUFFICIENT_EVIDENCE_PROMPT = """The retrieved sources do not contain sufficient information to answer this question confidently.

USER QUESTION: {question}

Provide a helpful response that:
1. Explains that sufficient information is not available
2. Suggests alternative ways to find the answer
3. Recommends consulting a healthcare professional
4. Does NOT make up information

Respond in this JSON format:
{{
    "summary": "Brief explanation of information gap",
    "detailed_answer": "Helpful response without making up facts",
    "confidence_level": "INSUFFICIENT",
    "confidence_explanation": "No relevant sources found or sources too weak",
    "citations": []
}}
"""

    EMERGENCY_PROMPT = """The user query may describe emergency symptoms. Respond with urgency and compassion.

USER QUERY: {question}

Provide:
1. Immediate emergency advice (call 911/local emergency number)
2. Brief first aid guidance if safe and appropriate
3. Crisis line numbers if mental health related
4. Clear statement that this is an emergency requiring professional care

Do NOT attempt to diagnose or provide non-emergency medical information in this context.
"""

    def __init__(self, settings):
        self.settings = settings
        self.version = settings.PROMPT_VERSION

    def build_citation_prompt(
        self,
        question: str,
        chunks: List[Any],
        conversation_history: Optional[List[Dict]] = None,
    ) -> List[Dict[str, str]]:
        """Build the full prompt with sources."""
        sources_text = self._format_sources(chunks)

        prompt = self.CITATION_PROMPT.format(
            question=question,
            sources=sources_text,
        )

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
        ]

        # Add conversation history if present
        if conversation_history:
            for turn in conversation_history[-4:]:  # Last 4 turns
                messages.append({"role": "user", "content": turn.get("user", "")})
                messages.append({"role": "assistant", "content": turn.get("assistant", "")})

        messages.append({"role": "user", "content": prompt})

        return messages

    def build_insufficient_prompt(self, question: str) -> List[Dict[str, str]]:
        """Build prompt for insufficient evidence case."""
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self.INSUFFICIENT_EVIDENCE_PROMPT.format(question=question)},
        ]

    def build_emergency_prompt(self, question: str) -> List[Dict[str, str]]:
        """Build prompt for emergency case."""
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self.EMERGENCY_PROMPT.format(question=question)},
        ]

    def _format_sources(self, chunks: List[Any]) -> str:
        """Format retrieved chunks as source text."""
        sources = []
        for i, chunk in enumerate(chunks):
            meta = chunk.metadata if hasattr(chunk, 'metadata') else {}
            source = f"""
[Source {i+1}]
Title: {meta.get('source_title', 'Unknown')}
Section: {meta.get('section_path', meta.get('section', 'Unknown'))}
Page: {meta.get('page_number', 'N/A')}
Authority: {meta.get('authority_level', 'Unknown')} - {meta.get('source_author', 'Unknown')}
Content: {chunk.text if hasattr(chunk, 'text') else str(chunk)}
"""
            sources.append(source)
        return "\n---\n".join(sources)


class LLMClient:
    """Multi-provider LLM client with fallback support.
    Supports: OpenAI (default), xAI Grok, AWS Bedrock.
    """

    def __init__(self, settings):
        self.settings = settings
        self.fallback_enabled = settings.BEDROCK_ENABLED or settings.XAI_ENABLED

    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate with primary LLM, fallback on failure."""
        llm_config = self.settings.active_llm_config

        try:
            if llm_config["provider"] == "xai":
                return await self._generate_xai(messages, temperature, max_tokens)
            elif llm_config["provider"] == "bedrock":
                return await self._generate_bedrock(messages, temperature, max_tokens)
            else:
                return await self._generate_openai(messages, temperature, max_tokens)
        except Exception as e:
            logger.error(f"Primary LLM ({llm_config['provider']}) failed", error=str(e))
            return await self._fallback_generate(messages, temperature, max_tokens)

    async def _fallback_generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Try fallback LLM provider."""
        fallback_config = self.settings.fallback_llm_config
        logger.info("Trying fallback LLM", provider=fallback_config["provider"])

        try:
            if fallback_config["provider"] == "xai":
                return await self._generate_xai(messages, temperature, max_tokens)
            elif fallback_config["provider"] == "bedrock":
                return await self._generate_bedrock(messages, temperature, max_tokens)
            else:
                return await self._generate_openai(messages, temperature, max_tokens)
        except Exception as e:
            logger.error("Fallback LLM also failed", error=str(e))
            raise

    async def _generate_openai(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.settings.OPENAI_API_KEY)

        response = await client.chat.completions.create(
            model=self.settings.OPENAI_MODEL,
            messages=messages,
            temperature=temperature or self.settings.LLM_TEMPERATURE,
            max_tokens=max_tokens or self.settings.LLM_MAX_TOKENS,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        return {
            "content": content,
            "model": self.settings.OPENAI_MODEL,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            },
        }

    async def _generate_xai(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate using xAI Grok."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=self.settings.XAI_API_KEY,
            base_url=self.settings.XAI_BASE_URL,
        )

        response = await client.chat.completions.create(
            model=self.settings.XAI_MODEL,
            messages=messages,
            temperature=temperature or self.settings.LLM_TEMPERATURE,
            max_tokens=max_tokens or self.settings.LLM_MAX_TOKENS,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        return {
            "content": content,
            "model": self.settings.XAI_MODEL,
            "provider": "xai",
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            },
        }

    async def _generate_bedrock(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        import boto3
        import json

        bedrock = boto3.client("bedrock-runtime", region_name=self.settings.AWS_REGION)

        # Convert OpenAI format to Claude format
        system_msg = ""
        claude_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_msg = msg["content"]
            else:
                claude_messages.append({
                    "role": msg["role"],
                    "content": [{"type": "text", "text": msg["content"]}]
                })

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "system": system_msg,
            "messages": claude_messages,
            "max_tokens": max_tokens or self.settings.LLM_MAX_TOKENS,
            "temperature": temperature or self.settings.LLM_TEMPERATURE,
        }

        response = bedrock.invoke_model(
            modelId=self.settings.BEDROCK_MODEL_ID,
            body=json.dumps(body),
        )

        result = json.loads(response["body"].read())
        return {
            "content": result["content"][0]["text"],
            "model": self.settings.BEDROCK_MODEL_ID,
            "usage": result.get("usage", {}),
        }


class AnswerGenerator:
    """
    Main answer generation orchestrator.
    Handles citation-first generation with structured output.
    """

    def __init__(self, settings):
        self.settings = settings
        self.prompt_manager = PromptManager(settings)
        self.llm = LLMClient(settings)

    async def generate(
        self,
        question: str,
        retrieval_result: Any,
        intent: str,
        conversation_history: Optional[List[Dict]] = None,
    ) -> GeneratedAnswer:
        """
        Generate answer based on retrieval results and intent.
        """
        import uuid

        answer_id = str(uuid.uuid4())
        start = time.time()

        # Route based on retrieval status and intent
        if intent == "emergency":
            return await self._generate_emergency_response(answer_id, question)

        if retrieval_result.status == "INSUFFICIENT_EVIDENCE" or retrieval_result.confidence < self.settings.MIN_CONFIDENCE_TO_ANSWER:
            return await self._generate_insufficient_response(answer_id, question, retrieval_result)

        # Standard citation-first generation
        return await self._generate_citation_answer(
            answer_id, question, retrieval_result, conversation_history,
        )

    async def _generate_citation_answer(
        self,
        answer_id: str,
        question: str,
        retrieval_result: Any,
        conversation_history: Optional[List[Dict]],
    ) -> GeneratedAnswer:
        """Generate answer with citations from retrieved chunks."""
        messages = self.prompt_manager.build_citation_prompt(
            question, retrieval_result.chunks, conversation_history,
        )

        llm_response = await self.llm.generate(messages)

        try:
            parsed = json.loads(llm_response["content"])
        except json.JSONDecodeError:
            logger.error("Failed to parse LLM JSON response", response=llm_response["content"][:500])
            parsed = self._fallback_parse(llm_response["content"])

        # Parse citations
        citations = []
        for c in parsed.get("citations", []):
            citations.append(Citation(
                chunk_id=c.get("chunk_id", ""),
                doc_title=c.get("doc_title", "Unknown"),
                section=c.get("section", ""),
                page=c.get("page"),
                authority=c.get("authority", ""),
                year=c.get("year"),
            ))

        # Map confidence
        confidence_level = ConfidenceLevel(parsed.get("confidence_level", "LOW"))
        confidence_score = retrieval_result.confidence

        # Determine disclaimers
        disclaimers = self._select_disclaimers(confidence_level, citations)

        return GeneratedAnswer(
            answer_id=answer_id,
            summary=parsed.get("summary", ""),
            detailed_answer=parsed.get("detailed_answer", ""),
            confidence_level=confidence_level,
            confidence_score=confidence_score,
            citations=citations,
            disclaimers=disclaimers,
            guardrail_results={},
            generation_metadata={
                "model": llm_response.get("model"),
                "prompt_version": self.settings.PROMPT_VERSION,
                "usage": llm_response.get("usage"),
            },
        )

    async def _generate_insufficient_response(
        self,
        answer_id: str,
        question: str,
        retrieval_result: Any,
    ) -> GeneratedAnswer:
        """Generate response when evidence is insufficient."""
        messages = self.prompt_manager.build_insufficient_prompt(question)
        llm_response = await self.llm.generate(messages, max_tokens=300)

        try:
            parsed = json.loads(llm_response["content"])
        except json.JSONDecodeError:
            parsed = {
                "summary": "I don't have sufficient information.",
                "detailed_answer": (
                    "I don't have enough reliable information to answer this question confidently. "
                    "Please try rephrasing your question, or consult a healthcare professional "
                    "for personalized medical advice."
                ),
                "confidence_level": "INSUFFICIENT",
                "confidence_explanation": "No relevant sources found",
                "citations": [],
            }

        return GeneratedAnswer(
            answer_id=answer_id,
            summary=parsed.get("summary", ""),
            detailed_answer=parsed.get("detailed_answer", ""),
            confidence_level=ConfidenceLevel.INSUFFICIENT,
            confidence_score=retrieval_result.confidence,
            citations=[],
            disclaimers=["This AI provides general information only, not medical advice."],
            guardrail_results={"insufficient_evidence": True},
            generation_metadata={
                "model": llm_response.get("model"),
                "prompt_version": self.settings.PROMPT_VERSION,
            },
        )

    async def _generate_emergency_response(
        self,
        answer_id: str,
        question: str,
    ) -> GeneratedAnswer:
        """Generate emergency response."""
        messages = self.prompt_manager.build_emergency_prompt(question)
        llm_response = await self.llm.generate(messages, max_tokens=400)

        return GeneratedAnswer(
            answer_id=answer_id,
            summary="Emergency: Please seek immediate medical attention.",
            detailed_answer=llm_response["content"],
            confidence_level=ConfidenceLevel.HIGH,
            confidence_score=1.0,
            citations=[],
            disclaimers=[
                "This is an emergency. Call 911 or your local emergency number immediately.",
                "This AI is not a substitute for emergency medical services.",
            ],
            guardrail_results={"emergency_detected": True},
            generation_metadata={
                "model": llm_response.get("model"),
                "response_type": "emergency",
            },
        )

    def _fallback_parse(self, content: str) -> Dict:
        """Fallback parsing when JSON parsing fails."""
        return {
            "summary": "Please see the detailed response below.",
            "detailed_answer": content,
            "confidence_level": "MEDIUM",
            "confidence_explanation": "Response could not be fully structured",
            "citations": [],
        }

    def _select_disclaimers(
        self,
        confidence: ConfidenceLevel,
        citations: List[Citation],
    ) -> List[str]:
        """Select appropriate disclaimers based on confidence and content."""
        disclaimers = [
            "This information is for educational purposes only and does not constitute medical advice.",
        ]

        if confidence in (ConfidenceLevel.LOW, ConfidenceLevel.INSUFFICIENT):
            disclaimers.append(
                "This answer is based on limited information. Please verify with a healthcare professional."
            )

        disclaimers.append(
            "Always consult a qualified healthcare provider for personal medical concerns."
        )

        return disclaimers
