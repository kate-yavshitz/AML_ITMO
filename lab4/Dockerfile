FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libsndfile1 — бэкенд чтения wav для torchaudio
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Зависимости torch ставим из обычного PyPI заранее: индекс download.pytorch.org
# не хостит пакеты вроде typing-extensions/flit_core, и при --index-url на него
# pip не может собрать sdist (ошибка "No matching distribution found for flit_core").
RUN pip install "typing-extensions==4.12.2"

# torch 1.13.1 + cu116 — последняя связка, совместимая с драйвером 512.78 (CUDA 11.6).
# На машине без GPU те же колёса работают в CPU-режиме.
# Если драйвер новее (>= 525), лучше собрать с современным torch (см. README):
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 \
#                --build-arg TORCH_VERSION="torch==2.2.2 torchaudio==2.2.2" ...
# Важно: cu121 — последняя ветка с поддержкой Maxwell/Pascal (GTX TITAN X, GTX 10xx);
# для них cu124+ не подходит.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu116
ARG TORCH_VERSION="torch==1.13.1 torchaudio==0.13.1"
RUN pip install ${TORCH_VERSION} --index-url ${TORCH_INDEX_URL}

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . /app
WORKDIR /app

# Датасет/манифесты сюда; сюда же пишутся чекпоинт и отчёт:
#   docker run --rm -v ${PWD}/out:/app/out diffusion-denoiser   (PowerShell)
VOLUME ["/app/data", "/app/out"]

CMD ["python", "main.py"]
