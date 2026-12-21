# Minimal MiniMax H3 RefMod extractor for Runpod Serverless.
# Only the 5.2 GB H3 video VAE is baked in; no 29B DiT, no ComfyUI server.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG COMFYUI_COMMIT=3c786618c44d24ee483cc5a5ca9f943e10a8ee3a
ARG MINIMAX_COMMIT=54f93eb6569fe35c9303e9bceb1c8b66c5722bbf

RUN git init /opt/ComfyUI && cd /opt/ComfyUI \
    && git remote add origin https://github.com/comfyanonymous/ComfyUI.git \
    && git fetch --depth 1 origin ${COMFYUI_COMMIT} \
    && git checkout --detach FETCH_HEAD \
    && rm -rf .git

RUN git init /opt/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3Mod \
    && cd /opt/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3Mod \
    && git remote add origin https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod.git \
    && git fetch --depth 1 origin ${MINIMAX_COMMIT} \
    && git checkout --detach FETCH_HEAD \
    && rm -rf .git

# ComfyUI's Python deps. torch is already in the base image; requirements only
# names it unversioned and torchvision resolves to a matching 0.29.x.
RUN pip install --break-system-packages --no-cache-dir -r /opt/ComfyUI/requirements.txt \
    && pip install --break-system-packages --no-cache-dir runpod

# Bake the exact H3 video VAE the template's RefMod - Images workflow uses.
RUN mkdir -p /opt/models/vae \
    && curl -L --retry 5 --retry-delay 3 -o /opt/models/vae/minimax_h3_video_vae_fp16.safetensors \
       https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors \
    && echo "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522  /opt/models/vae/minimax_h3_video_vae_fp16.safetensors" | sha256sum -c -

COPY handler.py /opt/handler.py

ENV COMFY_ROOT=/opt/ComfyUI \
    MINIMAX_MOD_ROOT=/opt/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3Mod \
    REFMOD_VAE=/opt/models/vae/minimax_h3_video_vae_fp16.safetensors \
    PYTHONPATH=/opt/ComfyUI:/opt/ComfyUI/custom_nodes/ComfyUI-MiniMaxH3Mod

# Keep pip from trying to fetch at runtime and silence telemetry.
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV PYTHONUNBUFFERED=1

CMD ["python", "-u", "/opt/handler.py"]
