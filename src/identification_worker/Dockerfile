FROM nvcr.io/nvidia/pytorch:25.03-py3

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget \
        git \
        ffmpeg \
        libsm6 \
        libxext6 \
        tesseract-ocr \
        exiftool \
        libwebp-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY ./src/identification_worker/requirements.txt /root/resources/requirements.txt

RUN --mount=type=cache,id=wrid-identification-pip,target=/root/.cache/pip \
    pip install --upgrade pip build && \
    pip install --compile -r /root/resources/requirements.txt

# SAM3 weights are downloaded at runtime via HF_TOKEN (see download_sam3_checkpoint_if_missing)
RUN --mount=type=cache,id=wrid-identification-pip,target=/root/.cache/pip \
    pip install \
        git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf \
        git+https://github.com/facebookresearch/sam3.git@46957e47805eaa273f4aa7bbbd25a88bca9108ce

RUN --mount=type=cache,id=wrid-identification-pip,target=/root/.cache/pip \
    pip install pytorch_metric_learning==2.8.1 transformers==4.46.3 omegaconf opencv-python-headless==4.10.0.84 && \
    pip install --no-deps \
        git+https://github.com/cvg/LightGlue.git@edb2b838efb2ecfe3f88097c5fad9887d95aedad \
        git+https://github.com/cvg/glue-factory.git@1f56839db2242929960d70f85bfac6c19ef2821c

COPY ./src/identification_worker/sam3-best-mask.patch /tmp/sam3-best-mask.patch
RUN cd "$(python -c 'from importlib.metadata import distribution; print(distribution("sam3").locate_file(""))')" && \
    git apply /tmp/sam3-best-mask.patch && rm /tmp/sam3-best-mask.patch

COPY ./src/identification_worker/wildlife-tools /identification_worker/wildlife-tools
RUN --mount=type=cache,id=wrid-identification-pip,target=/root/.cache/pip \
    pip install -e /identification_worker/wildlife-tools --no-deps

COPY ./src/wildlife_model_cache.py /opt/wildlife/
ENV PYTHONPATH=/opt/wildlife
COPY ./src/identification_worker /identification_worker

ENV APP_DIR='/identification_worker'
WORKDIR $APP_DIR
CMD C_FORCE_ROOT=false celery -A worker.identification_worker worker --pool threads --concurrency 1 --loglevel info --queues identification_worker
