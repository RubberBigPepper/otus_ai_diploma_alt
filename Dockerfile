FROM python:3.12-slim
WORKDIR /app
ENV LLM_BASE_URL=http://host.docker.internal:11434/v1 \
    LLM_MODEL=qwen3:8b
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py index.html ./
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
