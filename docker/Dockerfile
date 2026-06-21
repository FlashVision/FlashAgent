FROM python:3.11-slim AS base

LABEL maintainer="Gaurav14cs17"
LABEL description="FlashAgent — Production-grade Agentic AI Framework"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY flashagent/ ./flashagent/

RUN pip install -e ".[all]"

COPY configs/ ./configs/
COPY examples/ ./examples/

EXPOSE 8000

ENTRYPOINT ["flashagent"]
CMD ["version"]
