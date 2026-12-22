FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[api]"

EXPOSE 8000

# The module-level app is seeded with the sample corpus, so the container
# answers questions immediately. POST /documents to add your own corpus.
CMD ["uvicorn", "citation_verified_rag_api.api:app", "--host", "0.0.0.0", "--port", "8000"]
