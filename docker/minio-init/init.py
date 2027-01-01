"""Crée les buckets documentaires et MLflow au premier démarrage."""
import os
import time

from minio import Minio

client = Minio(
    os.environ["MINIO_ENDPOINT"],
    access_key=os.environ["MINIO_ROOT_USER"],
    secret_key=os.environ["MINIO_ROOT_PASSWORD"],
    secure=False,
)
for _ in range(60):
    try:
        client.list_buckets()
        break
    except Exception:
        time.sleep(2)
else:
    raise SystemExit("MinIO n'est pas devenu disponible après 120 secondes.")

for bucket in (os.environ["MINIO_BUCKET_DOCUMENTS"], os.environ["MLFLOW_BUCKET"]):
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
        print(f"Bucket créé : {bucket}")
    else:
        print(f"Bucket déjà présent : {bucket}")
