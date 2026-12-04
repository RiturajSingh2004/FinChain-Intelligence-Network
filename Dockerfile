FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies first for layer caching
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY fin ./fin
COPY agents ./agents
COPY config ./config
COPY data/sample_holdings.csv ./data/sample_holdings.csv
COPY app.py config.py gradio_app.py launcher.py ./

RUN uv sync --frozen --no-dev

ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
ENV NO_PROXY=127.0.0.1,localhost

EXPOSE 7860

CMD ["uv", "run", "fin-web", "--host", "0.0.0.0", "--port", "7860"]
