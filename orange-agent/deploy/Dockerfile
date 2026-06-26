FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY orange-common ./orange-common
COPY orange-agent ./orange-agent
COPY orange-channel ./orange-channel
COPY orange-gateway ./orange-gateway

RUN python -m pip install --no-cache-dir -e .

RUN mkdir -p /app/config
COPY config/orange-agent.yaml /app/config/orange-agent.yaml

EXPOSE 8081

CMD [
  "orange-agent",
  "--config",
  "/app/config/orange-agent.yaml",
  "--graph-config",
  "/app/config/orange-agent.yaml",
  "--host",
  "0.0.0.0",
  "--port",
  "8081"
]
