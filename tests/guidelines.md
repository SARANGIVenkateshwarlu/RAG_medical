# tests/ - Test Suites

## Structure

```
tests/
├── unit/              # Fast, isolated tests (no external services)
│   └── test_guardrails.py
├── integration/       # Tests with real services (DB, Redis)
├── e2e/               # End-to-end API tests
└── evaluation/
    └── golden-dataset-sample.json
```

## Running Tests

```bash
make test              # Unit tests
make test-integration  # Integration tests
make coverage          # With coverage report
```

## Golden Dataset

`evaluation/golden-dataset-sample.json` contains 10 SME-curated Q&A pairs.

Expand this to 500+ entries for production use. Each entry needs:
- `query`: User question
- `relevant_chunk_ids`: Expected retrieved chunks
- `expected_answer`: Ideal response
- `should_refuse`: Whether the system should refuse
- `is_emergency`: Whether emergency detection should trigger
- `hallucination_detected`: Whether answer contains hallucinations
- `relevance_score`: 1-5 human rating
- `faithfulness_score`: 0-1 factual grounding score

## CI/CD Integration

Tests run automatically in GitHub Actions:
1. Lint (ruff, black, mypy)
2. Unit tests
3. Integration tests (with PostgreSQL + Redis services)
4. Evaluation gate (must pass thresholds in `evaluation/thresholds.yml`)
5. Build Docker image
6. Deploy to staging + smoke test
7. Deploy to production (manual approval)
