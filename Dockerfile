FROM python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY . /app

RUN --mount=type=secret,id=proxy_ca \
    --mount=type=secret,id=smoke_script,mode=0444 \
    --mount=type=secret,id=smoke_pdf,mode=0444 \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr=5.5.0-1+b1 libtesseract5=5.5.0-1+b1 tesseract-ocr-eng=1:4.1.0-2 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 operia && useradd -u 10001 -g 10001 --no-create-home operia \
    && chmod -R a+rX /app \
    && (if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
        python -m pip install --require-hashes -r /app/reports/session13/runtime-requirements.txt) \
    && if [ -f /run/secrets/smoke_script ]; then runuser -u operia -- python /run/secrets/smoke_script; fi

USER 10001:10001
EXPOSE 3000
HEALTHCHECK --interval=15s --timeout=3s --start-period=25s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3000/ready', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "operia.serving.api:app", "--host", "0.0.0.0", "--port", "3000", "--no-access-log", "--limit-concurrency", "16"]
