FROM python:3.11-slim
RUN pip install --no-cache-dir minio==7.2.15
COPY init.py /init.py
CMD ["python", "/init.py"]
