# Contributor Guide

This project is a final year undergraduate project. If you are helping implement it (or an LLM is picking this up), follow these rules exactly.

## Before writing any code

1. Read `MASTER_TECHNICAL_SPEC.docx` fully — it defines every table, endpoint, and data flow.
2. Check the section you are implementing in the spec before writing a single function.
3. Use the folder structure in Section 3 of the spec. Do not create files in new locations.

## Coding conventions

- **Python**: Follow PEP 8. Use `black` for formatting (`black src/ api/ tests/`).
- **Naming**: snake_case for files, functions, variables. PascalCase for classes only.
- **Type hints**: All function signatures must have type hints.
- **Docstrings**: Every public function needs a one-line docstring minimum.
- **No hardcoded paths**: Use the `MODEL_PATH`, `DATABASE_URL` etc. from `.env` via `pydantic-settings`.

## Implementing a feature

1. Write the function in `src/` or `api/`.
2. Write a test in `tests/` before or immediately after.
3. Run `pytest tests/` — all tests must pass before committing.
4. Commit with a clear message: `feat: add BERTopic clustering pipeline` or `fix: handle missing star_rating in predictions`.

## Database changes

- Never alter the DB schema directly in production.
- Add new columns to `src/database/models.py` first.
- Document the change in a comment with the date.

## API changes

- All new endpoints must be added to `api/routers/` not to `api/main.py`.
- Every new endpoint needs a Pydantic response schema in `api/schemas.py`.
- Test new endpoints with Postman before marking them done.

## Git workflow

```bash
git checkout -b feat/your-feature-name
# do your work
git add .
git commit -m "feat: your message"
git push origin feat/your-feature-name
# open PR to main
```

## The 10-step data flow

Always follow the order in Section 6 of the spec. Do not run inference before preprocessing. Do not run clustering before inference. Do not run the API before the DB is populated.
