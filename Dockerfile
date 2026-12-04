FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.9  /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml .
COPY uv.lock .
RUN uv sync --frozen --no-dev --no-install-project

ENV PATH="/app/.venv/bin:$PATH"
RUN useradd -m -u 1000 appuser
COPY --chown=appuser:appuser app.py .
COPY --chown=appuser:appuser model/catboost_churn.cbm model/

USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
