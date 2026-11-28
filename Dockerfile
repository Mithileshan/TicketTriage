FROM python:3.10.20-slim-bookworm@sha256:019e31cc1f52e4139d338bca44f27b71339a9da261738fd80fab9cf4595152fc AS dependencies

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/tickettriage
COPY requirements-runtime.lock ./
RUN python -m pip install --no-deps --only-binary=:all: \
      --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-runtime.lock
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install --no-deps --no-build-isolation '.[transformer]' \
    && python -m pip check

FROM dependencies AS test
COPY requirements-test.lock ./
COPY tests ./tests
RUN python -m pip install --no-deps --only-binary=:all: -r requirements-test.lock \
    && python -m pip check \
    && python -m pytest -q

FROM dependencies AS runtime
ENV TICKETTRIAGE_RUNTIME=/bundle \
    HF_HOME=/tmp/huggingface \
    HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false
USER 65532:65532
EXPOSE 5000
HEALTHCHECK --interval=5s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:5000/readyz', timeout=2).close()"]
ENTRYPOINT ["python", "-m", "tickettriage.serve", "--host", "0.0.0.0"]
