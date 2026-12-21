#!/usr/bin/env python3
"""Runpod Serverless worker: MiniMax H3 RefMod from images.

Mirrors the template workflow `MiniMax H3/RefMod Studio/RefMod - Images.json`.
All node widgets of that workflow are exposed as API parameters, with the
workflow's saved values as defaults:

  FolderLoader: folder (implicit), max_items=8, max_frames=2, max_edge=1536
  Extract: name, mode="Full Reference", concept_type="identity",
           background_retention=0.0, ref_resolution=1024, pool_h=16, pool_w=16,
           latent_frames=16, identity/Refinement Steps, merge, motion_only,
           multiplier=1, max_tokens=16384, description="",
           extraction_preset="manual", budget_policy="error"
  Save: filename_prefix="", subfolder="people"

Only the H3 video VAE is loaded; the 29B DiT, audio VAE and ComfyUI server are
never used.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import sys
import tempfile
import threading
import time
import urllib.request
from typing import Any

import torch

COMFY_ROOT = os.environ.get("COMFY_ROOT", "/opt/ComfyUI")
MOD_ROOT = os.environ.get(
    "MINIMAX_MOD_ROOT", os.path.join(COMFY_ROOT, "custom_nodes", "ComfyUI-MiniMaxH3Mod")
)
VAE_PATH = os.environ.get(
    "REFMOD_VAE", "/opt/models/vae/minimax_h3_video_vae_fp16.safetensors"
)

# Workflow defaults (from the template's RefMod - Images.json)
DEFAULTS = {
    "max_items": 8,
    "max_frames": 2,          # only applies to videos; accepted for parity
    "max_edge": 1536,
    "mode": "Full Reference",
    "concept_type": "identity",
    "background_retention": 0.0,
    "ref_resolution": 1024,
    "pool_h": 16,
    "pool_w": 16,
    "latent_frames": 16,
    "merge": False,
    "motion_only": False,
    "multiplier": 1,
    "max_tokens": 16384,
    "description": "",
    "extraction_preset": "manual",
    "budget_policy": "error",
    "filename_prefix": "",
    "subfolder": "people",
}
MAX_INLINE_BYTES = 8 * 1024 * 1024

for p in (COMFY_ROOT, MOD_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import comfy.model_management  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402

import common as mm_common  # noqa: E402
from core import (  # noqa: E402
    CONCEPT_TYPES,
    H3RefMod,
    aspect_grid,
    fit_token_budget,
    normalize_mode,
    optimize_latent,
    optimize_latent_multi,
    pool_latent,
)

_VAE = None
_VAE_LOCK = threading.Lock()


def get_vae():
    global _VAE
    if _VAE is None:
        with _VAE_LOCK:
            if _VAE is None:
                if not os.path.exists(VAE_PATH):
                    raise RuntimeError(f"VAE file not found: {VAE_PATH}")
                device = comfy.model_management.get_torch_device()
                print(f"[refmod-worker] loading VAE {VAE_PATH} on {device}", flush=True)
                sd, metadata = comfy.utils.load_torch_file(VAE_PATH, return_metadata=True)
                vae = comfy.sd.VAE(sd=sd, metadata=metadata, device=device)
                vae.throw_exception_if_invalid()
                _VAE = vae
                print("[refmod-worker] VAE ready", flush=True)
    return _VAE


def _sanitize_name(name: str) -> str:
    name = (name or "").strip().replace("/", "_").replace("\\", "_")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    if not name:
        raise ValueError("name must not be empty")
    return name[:120]


def _decode_data_url(s: str) -> bytes:
    if s.startswith("data:"):
        _, _, s = s.partition(",")
    return base64.b64decode(s)


def _load_image_bytes(item: Any, index: int) -> tuple[str, bytes]:
    """Accept base64 string, data URL, dict {filename, data_base64}, or URL."""
    if isinstance(item, str):
        if item.startswith("http://") or item.startswith("https://"):
            req = urllib.request.Request(item, headers={"User-Agent": "refmod-worker/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read(MAX_INLINE_BYTES + 1)
            if len(data) > MAX_INLINE_BYTES:
                raise ValueError(f"image {index + 1} exceeds {MAX_INLINE_BYTES} bytes")
            return f"{index + 1:02d}.img", data
        return f"{index + 1:02d}.img", _decode_data_url(item)
    if isinstance(item, dict):
        fname = str(item.get("filename") or item.get("name") or f"{index + 1:02d}.img")
        if item.get("url"):
            return _load_image_bytes(item["url"], index)
        b64 = item.get("data_base64") or item.get("base64") or item.get("data")
        if not b64:
            raise ValueError(f"image {index + 1} dict needs data_base64 or url")
        return fname, _decode_data_url(str(b64))
    raise ValueError(f"unsupported image entry at index {index}")


def _get_bool(inp, key, default):
    v = inp.get(key, default)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _get_int(inp, key, default, lo=None, hi=None):
    v = inp.get(key, default)
    if v is None:
        v = default
    v = int(v)
    if lo is not None and v < lo:
        raise ValueError(f"{key} must be >= {lo} (got {v})")
    if hi is not None and v > hi:
        raise ValueError(f"{key} must be <= {hi} (got {v})")
    return v


def _get_float(inp, key, default, lo=None, hi=None):
    v = inp.get(key, default)
    if v is None:
        v = default
    v = float(v)
    if lo is not None and v < lo:
        raise ValueError(f"{key} must be >= {lo} (got {v})")
    if hi is not None and v > hi:
        raise ValueError(f"{key} must be <= {hi} (got {v})")
    return v


def _resolve_options(inp: dict) -> dict:
    """Validate/normalize every parameter exposed by the workflow."""
    mode_raw = str(inp.get("mode", DEFAULTS["mode"]))
    m = mode_raw.strip().lower()
    if m in ("full reference", "full", "encode"):
        mode = "encode"
    elif m in ("compressed reference", "compressed", "pooled", "training"):
        mode = "training"
    else:
        raise ValueError("mode must be 'Full Reference'/'encode' or 'Compressed Reference'/'training'")
    mode = normalize_mode(mode)

    preset = str(inp.get("extraction_preset", DEFAULTS["extraction_preset"])).strip()
    if preset not in ("manual", "identity_encode", "style_experimental", "motion_sequence"):
        raise ValueError("extraction_preset must be manual, identity_encode, style_experimental, or motion_sequence")

    concept_type = str(inp.get("concept_type", DEFAULTS["concept_type"])).strip()
    if concept_type not in CONCEPT_TYPES:
        raise ValueError(f"concept_type must be one of: {', '.join(CONCEPT_TYPES)}")

    budget_policy = str(inp.get("budget_policy", DEFAULTS["budget_policy"])).strip().lower()
    if budget_policy not in ("error", "truncate"):
        raise ValueError("budget_policy must be 'error' or 'truncate'")

    ref_resolution = _get_int(inp, "ref_resolution", DEFAULTS["ref_resolution"], 256, 2048)
    if ref_resolution % 64 != 0:
        raise ValueError("ref_resolution must be a multiple of 64")
    pool_h = _get_int(inp, "pool_h", DEFAULTS["pool_h"], 2, 64)
    pool_w = _get_int(inp, "pool_w", DEFAULTS["pool_w"], 2, 64)
    if pool_h % 2 or pool_w % 2:
        raise ValueError("pool_h and pool_w must be even")
    latent_frames = _get_int(inp, "latent_frames", DEFAULTS["latent_frames"], 1, 4096)
    max_tokens = _get_int(inp, "max_tokens", DEFAULTS["max_tokens"], 0, 2147483647)
    multiplier = _get_int(inp, "multiplier", DEFAULTS["multiplier"], 1, 64)
    identity = inp.get("identity")
    if identity is None:
        identity = 500 if mode == "training" else 0
    identity = _get_int({"identity": identity}, "identity", identity, 0, 2000)

    # Presets as implemented by MiniMaxH3RefModExtract.execute
    if preset == "identity_encode":
        mode, ref_resolution, identity, merge, motion_only = "encode", 1024, 0, False, False
    elif preset == "style_experimental":
        mode, pool_h, pool_w, identity, merge, motion_only = "training", 8, 8, 150, False, False
    elif preset == "motion_sequence":
        mode, pool_h, pool_w, merge, motion_only = "training", 16, 16, False, False
    else:
        merge = _get_bool(inp, "merge", DEFAULTS["merge"])
        motion_only = _get_bool(inp, "motion_only", DEFAULTS["motion_only"])

    if mode == "encode" and motion_only:
        motion_only = False  # ignored by the node in encode mode

    return {
        "mode": mode,
        "concept_type": concept_type,
        "background_retention": _get_float(inp, "background_retention", DEFAULTS["background_retention"], 0.0, 1.0),
        "ref_resolution": ref_resolution,
        "pool_h": pool_h,
        "pool_w": pool_w,
        "latent_frames": latent_frames,
        "identity": identity,
        "merge": merge,
        "motion_only": motion_only,
        "multiplier": multiplier,
        "max_tokens": max_tokens,
        "budget_policy": budget_policy,
        "extraction_preset": preset,
        "max_items": _get_int(inp, "max_items", DEFAULTS["max_items"], 1, 256),
        "max_frames": _get_int(inp, "max_frames", DEFAULTS["max_frames"], 2, 4800),
        "max_edge": _get_int(inp, "max_edge", DEFAULTS["max_edge"], 256, 4096),
        "description": str(inp.get("description", DEFAULTS["description"]) or ""),
        "filename_prefix": str(inp.get("filename_prefix", DEFAULTS["filename_prefix"]) or ""),
        "subfolder": str(inp.get("subfolder", DEFAULTS["subfolder"]) or ""),
    }


def _extract_refmod(images: list[tuple[str, bytes]], cfg: dict) -> tuple[str, bytes, dict]:
    vae = get_vae()
    device = comfy.model_management.get_torch_device()
    mode = cfg["mode"]
    ref_resolution = cfg["ref_resolution"]

    with tempfile.TemporaryDirectory(prefix="refmod-in-") as tmpdir:
        # FolderLoader: images sorted by filename; max_items caps the count.
        images = sorted(images, key=lambda kv: kv[0])[: cfg["max_items"]]
        paths = []
        for fname, data in images:
            base = os.path.basename(fname) or "image"
            if not os.path.splitext(base)[1]:
                base += ".img"
            p = os.path.join(tmpdir, base)
            with open(p, "wb") as f:
                f.write(data)
            paths.append(p)

        sources = [mm_common.load_image_file(p, max_edge=cfg["max_edge"]) for p in paths]
        if not sources:
            raise ValueError("no images provided")

        # Full Reference: stacked refs share the first image's canvas (cover-crop).
        canvas = None
        if mode == "encode" and len(sources) > 1:
            h, w = sources[0].shape[1], sources[0].shape[2]
            scale = min(1.0, ref_resolution / min(h, w))
            canvas = (
                max(32, round(w * scale / 32) * 32),
                max(32, round(h * scale / 32) * 32),
            )

        pool_grid = None
        if mode == "training":
            h0, w0 = sources[0].shape[1], sources[0].shape[2]
            pool_grid = aspect_grid(cfg["pool_h"], cfg["pool_w"], h0 / w0)
        gh, gw = pool_grid if pool_grid is not None else (cfg["pool_h"], cfg["pool_w"])

        frames = []
        shapes = []
        merge_refs = [] if (cfg["merge"] and mode == "training" and len(sources) > 1) else None
        for i, src in enumerate(sources, start=1):
            if mode == "encode":
                src = mm_common.resize_ref(src, ref_resolution, canvas)
            else:
                src = mm_common.resize_ref(src, ref_resolution, None)
            src = mm_common.ensure_min_size(src)
            print(f"[refmod-worker] image {i}: {tuple(src.shape)} mode={mode}", flush=True)
            with torch.no_grad():
                z = vae.encode(src.to(device)).float().cpu()
            if z.dim() != 5 or z.shape[1] != 24:
                raise ValueError(
                    f"Expected H3 video VAE latent [1,24,T,H,W], got {tuple(z.shape)}"
                )
            shapes.append(f"{z.shape[2]}x{z.shape[3]}x{z.shape[4]}")
            if mode == "encode":
                pooled = z.to(torch.float16)
            else:
                pooled = pool_latent(z, 1, gh, gw).to(torch.float16)
                if merge_refs is not None:
                    merge_refs.append((pooled.cpu(), z.float().cpu()))
                elif cfg["identity"] > 0:
                    print(f"[refmod-worker] image {i}: refining {cfg['identity']} steps", flush=True)
                    pooled = optimize_latent(pooled, z.float(), steps=cfg["identity"],
                                             progress_every=100)
            if merge_refs is None:
                frames.append(pooled)

        if merge_refs is not None:
            common_t = max(p.shape[2] for p, _ in merge_refs)
            init = torch.stack([
                pool_latent(p, common_t, gh, gw) for p, _ in merge_refs
            ]).mean(0)
            if cfg["identity"] > 0:
                init = optimize_latent_multi(init, [f for _, f in merge_refs],
                                             steps=cfg["identity"], progress_every=100)
            latent = init.to(torch.float16)
            merged_n = len(merge_refs)
        else:
            latent = torch.cat(frames, dim=2)
            merged_n = 0

        if cfg["multiplier"] > 1:
            latent = latent.repeat(1, 1, cfg["multiplier"], 1, 1)

        tokens = latent.shape[2] * (latent.shape[3] // 2) * (latent.shape[4] // 2)
        if cfg["max_tokens"] > 0 and tokens > cfg["max_tokens"]:
            if cfg["budget_policy"] == "error":
                raise ValueError(
                    f"RefMod '{_sanitize_name(cfg['name'])}' requires {tokens} visual tokens; "
                    f"budget is {cfg['max_tokens']}. Increase max_tokens, reduce extraction "
                    "settings, or set budget_policy='truncate'. Nothing was saved."
                )
            latent = fit_token_budget(latent, cfg["max_tokens"], cfg["name"])

        total_t = latent.shape[2]
        kind = "video" if total_t > 1 else "image"
        px_w, px_h = latent.shape[4] * 16, latent.shape[3] * 16
        if merged_n:
            src_kind = f"merge {merged_n} refs"
        elif len(frames) > 1:
            src_kind = "stack"
        else:
            src_kind = "image"
        tags = [f"{len(sources)} img, 0 vid"]
        if merged_n:
            tags.append(f"merged {merged_n} refs")
        if cfg["multiplier"] > 1:
            tags.append(f"x{cfg['multiplier']} repeat")
        if mode == "encode":
            pool_desc = f"full-res {px_w}x{px_h}px (short-edge cap {ref_resolution}px)"
        else:
            pool_desc = f"{total_t}x{gh}x{gw}"

        mod_name = _sanitize_name(cfg["filename_prefix"] + cfg["name"])
        mod = H3RefMod(
            name=mod_name,
            kind=kind,
            latent=latent,
            latent_h=latent.shape[3],
            latent_w=latent.shape[4],
            latent_t=total_t,
            mode=mode,
            source=src_kind,
            source_shape=" +".join(shapes),
            pool=pool_desc,
            optimize_steps=int(cfg["identity"]) if mode == "training" else 0,
            tags=tags,
            description=(cfg["description"] or "").strip(),
            concept_type=cfg["concept_type"],
        )

        out_base = os.path.join(tmpdir, mod_name)
        out_path = mod.save(out_base)
        with open(out_path, "rb") as f:
            data = f.read()
        meta = {
            "name": mod.name,
            "kind": mod.kind,
            "latent_frames": mod.latent_t,
            "latent_shape": list(mod.latent.shape),
            "tokens": mod.token_count,
            "source_shape": mod.source_shape,
            "images": len(sources),
            "mode": mode,
            "concept_type": mod.concept_type,
            "budget_policy": cfg["budget_policy"],
            "max_tokens": cfg["max_tokens"],
            "ref_resolution": ref_resolution,
            "subfolder": cfg["subfolder"],
        }
        return mod_name + ".safetensors", data, meta


def handler(event: dict) -> dict:
    inp = event.get("input") or {}
    raw_images = inp.get("images_base64") or inp.get("images") or inp.get("image_urls") or []
    if not isinstance(raw_images, list) or not raw_images:
        return {"error": "Provide input.images_base64 as a list of base64 images (or URLs)."}

    try:
        cfg = _resolve_options(inp)
        if len(raw_images) > cfg["max_items"]:
            raise ValueError(
                f"{len(raw_images)} images provided but max_items={cfg['max_items']}"
            )
        cfg["name"] = _sanitize_name(inp.get("name") or f"refmod_{time.strftime('%Y%m%d_%H%M%S')}")
        images = [_load_image_bytes(x, i) for i, x in enumerate(raw_images)]
        filename, data, meta = _extract_refmod(images, cfg)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    out = dict(meta)
    out.update({
        "filename": filename,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "data_base64": base64.b64encode(data).decode("ascii"),
    })
    return out


if __name__ == "__main__":
    import runpod

    try:
        get_vae()
    except Exception as exc:
        print(f"[refmod-worker] VAE preload failed: {exc}", flush=True)
    runpod.serverless.start({"handler": handler})
