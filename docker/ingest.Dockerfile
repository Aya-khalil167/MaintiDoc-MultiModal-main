FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
COPY requirements-ingestion.txt /app/requirements-ingestion.txt
RUN pip install --no-cache-dir -r /app/requirements-ingestion.txt
COPY sav /app/sav
ENTRYPOINT ["python"]
