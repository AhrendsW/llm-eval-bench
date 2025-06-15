FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml .
COPY src/ src/
COPY benchmarks/ benchmarks/

RUN uv sync --no-dev

ENTRYPOINT ["uv", "run", "eval-bench"]
