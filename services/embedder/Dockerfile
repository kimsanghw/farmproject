FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# PyMuPDF 계열이 환경에 따라 시스템 라이브러리를 요구하는 경우가 있어 최소 대비
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*

COPY requirements-embedder.txt .
RUN pip install --upgrade pip \
 && pip install --no-cache-dir -r requirements-embedder.txt

COPY app ./app

EXPOSE 8030
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8030"]
