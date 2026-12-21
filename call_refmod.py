#!/usr/bin/env python3
"""Call the refmod-images Runpod Serverless endpoint and save the RefMod locally.

Usage:
  export RUNPOD_API_KEY=...        # never commit this
  python3 call_refmod.py IMG [IMG ...] --dest ./outputs \
      --name my_reference [--param key=value ...]

Images may be files or a directory (image files in sorted order).
The endpoint returns base64 in the job result; this script verifies the
SHA-256 and writes the .safetensors atomically.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_ENDPOINT = os.environ.get("REFMOD_ENDPOINT_ID", "")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
MAX_IMAGES = 8
MAX_RUN_BYTES = 9_500_000      # /run payload limit is 10 MB; leave headroom
MAX_RUNSYNC_BYTES = 19_000_000  # /runsync payload limit is 20 MB


def api_request(url: str, key: str, method: str = "GET", body: dict | None = None,
                timeout: int = 120) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:2000]
        raise SystemExit(f"HTTP {e.code} from {url}: {detail}") from e
    return json.loads(raw)


def collect_images(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                full = os.path.join(p, name)
                if os.path.isfile(full) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                    out.append(full)
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise SystemExit(f"Image not found: {p}")
    # Match the workflow's FolderLoader: image files sorted by filename.
    out = sorted(out, key=lambda x: os.path.basename(x))
    if not out:
        raise SystemExit("No images found.")
    if len(out) > MAX_IMAGES:
        raise SystemExit(f"Too many images ({len(out)}); max is {MAX_IMAGES}.")
    return out


def parse_params(items: list[str]) -> dict:
    params = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--param must be key=value, got: {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise SystemExit(f"Empty parameter key in: {item!r}")
        try:
            params[k] = json.loads(v)
        except json.JSONDecodeError:
            params[k] = v
    return params


def main() -> int:
    ap = argparse.ArgumentParser(description="Create a RefMod through the Runpod Serverless API.")
    ap.add_argument("images", nargs="+", help="image files or a directory")
    ap.add_argument("--dest", default="./outputs",
                    help="destination directory, or a .safetensors file path")
    ap.add_argument("--name", default=None, help="RefMod name (default: timestamp name)")
    ap.add_argument("--endpoint-id", default=DEFAULT_ENDPOINT)
    ap.add_argument("--api-key", default=os.environ.get("RUNPOD_API_KEY", ""),
                    help="Runpod API key (default: $RUNPOD_API_KEY; never commit it)")
    ap.add_argument("--param", action="append", default=[],
                    help="any worker parameter as key=value (repeatable); see README")
    ap.add_argument("--params-json", default=None, help="JSON object of worker parameters")
    ap.add_argument("--poll-seconds", type=float, default=2.0)
    ap.add_argument("--timeout-seconds", type=int, default=1200)
    args = ap.parse_args()

    key = args.api_key.strip()
    if not key and sys.platform == "darwin":
        # Optional local fallback: macOS Keychain item named refmod-runpod-api-key.
        try:
            key = subprocess.check_output(
                ["security", "find-generic-password", "-s", "refmod-runpod-api-key", "-w"],
                stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            key = ""
    if not key:
        raise SystemExit(
            "Missing Runpod API key. Export RUNPOD_API_KEY (never commit it), or store it "
            "in the macOS Keychain with: security add-generic-password -a \"$USER\" "
            "-s refmod-runpod-api-key -w"
        )
    if not args.endpoint_id:
        raise SystemExit("Missing endpoint id: pass --endpoint-id or set REFMOD_ENDPOINT_ID.")

    params = {}
    if args.params_json:
        params.update(json.loads(args.params_json))
    params.update(parse_params(args.param))
    if args.name:
        params["name"] = args.name

    paths = collect_images(args.images)
    images = []
    for p in paths:
        with open(p, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        images.append({"filename": os.path.basename(p), "data_base64": b64})
    params["images"] = images

    payload_obj = {"input": params}
    payload = json.dumps(payload_obj).encode()
    if len(payload) > MAX_RUNSYNC_BYTES:
        raise SystemExit(
            f"Request payload is {len(payload)/1e6:.1f} MB; /runsync limit is 20 MB. "
            "Resize the photos or pass hosted image URLs via the images/image_urls field."
        )

    base = f"https://api.runpod.ai/v2/{args.endpoint_id}"
    deadline = time.time() + args.timeout_seconds
    if len(payload) <= MAX_RUN_BYTES:
        print(f"Submitting {len(images)} image(s) to {args.endpoint_id} via /run "
              f"({len(payload)/1e6:.2f} MB)...", file=sys.stderr)
        submitted = api_request(base + "/run", key, "POST", payload_obj)
        job_id = submitted.get("id")
        if not job_id:
            raise SystemExit(f"No job id in response: {submitted}")
        print(f"Job {job_id} submitted; waiting...", file=sys.stderr)
        status = None
        while True:
            status = api_request(base + f"/status/{job_id}", key)
            st = status.get("status")
            if st in ("COMPLETED", "FAILED", "TIMED_OUT", "CANCELLED"):
                break
            if time.time() > deadline:
                raise SystemExit(f"Timed out waiting for job {job_id} (last status {st}).")
            time.sleep(args.poll_seconds)
    else:
        # /run payload limit is 10 MB; 3-5 full-size PNGs can exceed it base64-encoded.
        # /runsync accepts 20 MB and can wait up to 570 s server-side.
        print(f"Submitting {len(images)} image(s) to {args.endpoint_id} via /runsync "
              f"({len(payload)/1e6:.2f} MB)...", file=sys.stderr)
        submitted = api_request(base + "/runsync?wait=570000", key, "POST", payload_obj,
                                timeout=600)
        job_id = submitted.get("id") or "runsync"
        status = submitted
        while status.get("status") not in ("COMPLETED", "FAILED", "TIMED_OUT", "CANCELLED"):
            if not submitted.get("id"):
                raise SystemExit(f"No job id in response: {submitted}")
            if time.time() > deadline:
                raise SystemExit(f"Timed out waiting for job {job_id} (last status {status.get('status')}).")
            time.sleep(args.poll_seconds)
            status = api_request(base + f"/status/{job_id}", key)

    if status.get("status") != "COMPLETED":
        raise SystemExit(f"Job {job_id} ended with {status.get('status')}: "
                         f"{json.dumps(status.get('error') or status)[:2000]}")

    out = status.get("output") or {}
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except json.JSONDecodeError:
            raise SystemExit(f"Unexpected string output: {out[:1000]}")
    if out.get("error"):
        raise SystemExit(f"Worker error: {out['error']}")
    data_b64 = out.get("data_base64")
    if not data_b64:
        raise SystemExit(f"Job completed without data_base64: {list(out)}")
    raw = base64.b64decode(data_b64)
    sha = hashlib.sha256(raw).hexdigest()
    if out.get("sha256") and sha != out["sha256"]:
        raise SystemExit(f"SHA-256 mismatch: got {sha}, expected {out['sha256']}")

    filename = out.get("filename") or "refmod.safetensors"
    dest = os.path.expanduser(args.dest)
    if dest.endswith(os.sep) or os.path.isdir(dest) or not dest.lower().endswith(".safetensors"):
        os.makedirs(dest, exist_ok=True)
        dest_path = os.path.join(dest, filename)
    else:
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        dest_path = dest
    tmp = dest_path + ".part"
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, dest_path)

    summary = {
        "saved": dest_path,
        "filename": filename,
        "size": len(raw),
        "sha256": sha,
        "job_id": job_id,
        "delayTime_ms": status.get("delayTime"),
        "executionTime_ms": status.get("executionTime"),
        "workerId": status.get("workerId"),
        "refmod": {k: out.get(k) for k in (
            "name", "kind", "latent_frames", "latent_shape", "tokens",
            "source_shape", "mode", "concept_type", "ref_resolution",
            "max_tokens", "budget_policy",
        ) if k in out},
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
