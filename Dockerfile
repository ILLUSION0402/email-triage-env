FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi uvicorn pydantic

COPY environment.py .
COPY openenv.yaml .
COPY inference.py .
COPY README.md .

EXPOSE 7860

CMD ["uvicorn", "environment:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
