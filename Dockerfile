FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.render.txt .
RUN pip install --no-cache-dir -r requirements.render.txt

COPY dash_app.py .
COPY resultados/ ./resultados/
COPY modelos/ ./modelos/

EXPOSE 8050

CMD ["sh", "-c", "gunicorn dash_app:server --bind 0.0.0.0:${PORT:-8050} --workers 1 --threads 2 --timeout 120"]
