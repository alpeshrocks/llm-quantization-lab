FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    VECLIB_MAXIMUM_THREADS=4 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml .python-version LICENSE README.md ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts

RUN uv sync --extra dev --no-cache

ENTRYPOINT ["uv", "run", "llm-quant"]
CMD ["demo"]
