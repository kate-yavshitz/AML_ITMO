FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XDG_CACHE_HOME=/app/data/.cache \
    HF_HOME=/app/data/.cache/huggingface

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# По умолчанию — полный демо-прогон: скачивание данных, обучение, отчёт.
# Данные и отчёты монтируются наружу:
#   docker build -t lab3-rl .
#   docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/reports:/app/reports \
#       -v $(pwd)/checkpoints:/app/checkpoints lab3-rl
CMD ["bash", "scripts/run_all.sh", "configs/demo.yaml"]
