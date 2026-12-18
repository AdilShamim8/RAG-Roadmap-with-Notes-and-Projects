FROM python:3.12-slim

LABEL org.opencontainers.image.title="rag-engineering-capstone" \
      org.opencontainers.image.description="Enterprise Knowledge Assistant reference service (RAG curriculum capstone)" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/AdilShamim8/RAG-Roadmap-with-Notes-and-Projects"

# Do not run as root
RUN addgroup --system app && adduser --system --ingroup app app

WORKDIR /app

# Install the package with API extras first (layer cache: dependencies change less than code)
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Capstone application code
COPY projects/06-production-capstone ./projects/06-production-capstone

# Writable data directory for the persistent store (mounted as a volume in compose)
RUN mkdir -p /app/data && chown -R app:app /app/data
ENV RAG_DATA_DIR=/app/data

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status==200 else 1)"

WORKDIR /app/projects/06-production-capstone
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
