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
COPY orange-gateway/deploy/gateway-sw/config/orange-gateway-sw.yaml /app/config/orange-gateway-sw.yaml

CMD [
  "orange-gateway-sw",
  "--config",
  "/app/config/orange-gateway-sw.yaml"
]
