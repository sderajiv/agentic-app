FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first: this layer is cached unless requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY tools.py agent_free.py api.py ./
COPY notes ./notes

# Run as non-root (security best practice)
RUN useradd -m appuser
USER appuser

EXPOSE 8000
# Platforms like Render/Cloud Run inject $PORT
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
