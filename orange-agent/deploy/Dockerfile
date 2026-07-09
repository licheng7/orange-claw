FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY orange-common ./orange-common
COPY orange-agent ./orange-agent

RUN python -m pip install --no-cache-dir -e .

COPY skill ./skill

RUN mkdir -p /app/config
COPY config/orange-agent.yaml /app/config/orange-agent.yaml
COPY config/ORANGE-AGENT.md /app/config/ORANGE-AGENT.md

EXPOSE 8081

CMD ["orange-agent", "--config", "/app/config/orange-agent.yaml", "--graph-config", "/app/config/orange-agent.yaml", "--host", "0.0.0.0", "--port", "8081"]
