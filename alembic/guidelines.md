# alembic/ - Database Migrations

## Files

| File | Purpose |
|------|---------|
| `alembic.ini` | Alembic configuration |
| `env.py` | Async migration environment |
| `versions/001_initial_schema.py` | Initial DB schema (5 tables) |

## Tables Created

| Table | Purpose |
|-------|---------|
| `conversations` | Chat session metadata |
| `messages` | Query/response pairs with full audit trail |
| `feedback` | User thumbs up/down ratings |
| `audit_log` | Immutable audit trail (partitioned by month) |
| `documents` | Ingested document registry |

## Commands

```bash
make migrate        # Run all pending migrations
make migrate-down   # Rollback one migration

# Manual commands
alembic upgrade head      # Apply all
alembic downgrade -1     # Rollback one
alembic revision --autogenerate -m "description"  # Create new migration
```
