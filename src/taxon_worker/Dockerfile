FROM mjirik/wrid-mlbase:23.05

# The old NVIDIA base configures an unavailable extra pip index in several files.
# Recheck this workaround when upgrading to a newer PyTorch/CUDA base image:
# it may no longer be needed there. Upgrading the torch wheel alone will not fix it.
# Keep PyPI, other settings, and explicit --index-url options intact.
RUN python - <<'PY'
from configparser import ConfigParser
from pathlib import Path

for filename in (
    "/etc/xdg/pip/pip.conf",
    "/etc/pip.conf",
    "/usr/pip.conf",
    "/root/.pip/pip.conf",
    "/root/.config/pip/pip.conf",
):
    path = Path(filename)
    if not path.is_file():
        continue
    config = ConfigParser(interpolation=None)
    config.read(path)
    changed = False
    for section in config.sections():
        for option in ("extra-index-url", "trusted-host"):
            if not config.has_option(section, option):
                continue
            values = config.get(section, option).split()
            kept = [value for value in values if value.rstrip("/") not in (
                "https://pypi.ngc.nvidia.com", "http://pypi.ngc.nvidia.com", "pypi.ngc.nvidia.com",
            )]
            if kept != values:
                changed = True
                if kept:
                    config.set(section, option, "\n".join(kept))
                else:
                    config.remove_option(section, option)
    if changed:
        with path.open("w") as output:
            config.write(output)
PY

# MegaDetector weights and YOLOv5 Hub code are cached in /shared_data at runtime.
RUN --mount=type=cache,id=wrid-taxon-pip,target=/root/.cache/pip \
    pip install pillow==10.3.0 tqdm==4.66.3

# install torch and flash-attn to match sam3 requirements
RUN --mount=type=cache,id=wrid-taxon-pip,target=/root/.cache/pip \
    pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip uninstall -y flash-attn && \
    pip install --no-cache-dir flash-attn --no-build-isolation
RUN --mount=type=cache,id=wrid-taxon-pip,target=/root/.cache/pip \
    pip install git+https://github.com/facebookresearch/sam3.git@46957e47805eaa273f4aa7bbbd25a88bca9108ce
# SAM3 weights are downloaded at runtime via HF_TOKEN (see download_sam3_checkpoint_if_missing)
ENV TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

COPY ./src/taxon_worker/requirements.txt /root/resources/requirements.txt

# Clear the base image's cv2 files before installing the one headless wheel.
RUN --mount=type=cache,id=wrid-taxon-pip,target=/root/.cache/pip \
    pip install --upgrade pip build && \
    pip uninstall -y opencv-python opencv-python-headless opencv opencv-contrib-python opencv-contrib-python-headless cv2 && \
    rm -rf /usr/local/lib/python3.10/dist-packages/cv2* /usr/local/lib/python3.10/site-packages/cv2* && \
    pip install --compile -r /root/resources/requirements.txt

COPY ./src/wildlife_model_cache.py /opt/wildlife/
ENV PYTHONPATH=/opt/wildlife
COPY ./src/taxon_worker /taxon_worker

ENV APP_DIR='/taxon_worker'
WORKDIR $APP_DIR
CMD C_FORCE_ROOT=false celery -A worker.taxon_worker worker --pool threads --concurrency 1 --loglevel info --queues taxon_worker
