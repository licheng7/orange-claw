FROM node:20-slim AS web-ui-build

WORKDIR /app/orange-channel/web-ui

COPY orange-channel/web-ui/package*.json ./
RUN npm ci

COPY orange-channel/web-ui ./
RUN npm run build

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY orange-common ./orange-common
COPY orange-agent ./orange-agent
COPY orange-channel ./orange-channel
COPY orange-gateway ./orange-gateway
COPY --from=web-ui-build /app/orange-channel/src/orange_channel/web_ui/static ./orange-channel/src/orange_channel/web_ui/static

RUN python -m pip install --no-cache-dir -e .

EXPOSE 3000

CMD [
  "orange-channel",
  "web-ui",
  "start",
  "--host",
  "0.0.0.0",
  "--port",
  "3000",
  "--gateway-url",
  "http://orange-gateway:8080"
]
