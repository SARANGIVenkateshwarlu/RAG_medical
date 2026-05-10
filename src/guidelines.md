# src/ - Application Source Code

All production Python source code lives here.

## Folder Structure

| Folder | Purpose | Key Files |
|--------|---------|-----------|
| `main.py` | FastAPI app factory, lifespan management | Entry point |
| `config/` | Pydantic settings, secrets management | `settings.py` |
| `api/` | HTTP routes, middleware, request/response models | `routes.py`, `middleware.py` |
| `guardrails/` | Input/output safety validation | `input_validator.py`, `output_validator.py` |
| `retrieval/` | Hybrid search (dense + sparse + re-rank) | `hybrid_retriever.py` |
| `generation/` | LLM answer generation with citations | `answer_generator.py` |
| `ingestion/` | Document parsing, chunking, embedding | `document_processor.py` |
| `observability/` | Tracing, audit logging | `tracing.py`, `audit_logger.py` |
| `evaluation/` | Quality metrics and testing | `evaluator.py` |
| `templates/` | Frontend HTML (chat UI) | `chat.html` |

## Adding a New Module

1. Create a new folder under `src/`
2. Add `__init__.py` (can be empty)
3. Add your module files
4. Import in `src/main.py` or relevant router
5. Add tests in `tests/unit/`

## Code Standards

- All functions must have docstrings
- Use type hints on function signatures
- Use `structlog` for logging (not print)
- Never hardcode secrets - use `get_settings()`
- Handle exceptions - never leak internal errors to client
