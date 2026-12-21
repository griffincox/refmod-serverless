# MiniMax H3 RefMod — Runpod Serverless worker

Creates a MiniMax H3 `.safetensors` RefMod from a set of images, matching the
template workflow **`MiniMax H3 / RefMod Studio / RefMod - Images.json`**
(HearmemanAI). Only the 5.2 GB H3 video VAE is loaded — no 29B DiT, no audio
VAE, no ComfyUI server.

## Security

**Never commit secrets or credentials.** See [AGENTS.md](AGENTS.md). Pass the
Runpod key through `RUNPOD_API_KEY` or the local keychain.

**Never commit source material or PII either.** This includes photos, videos,
audio, reference images, generated RefMods, `.safetensors` outputs, names,
emails, addresses, or any other personal or sensitive data. Keep inputs and
outputs outside the repository; use local paths and a destination outside the
repo.

## Deployment

Deploy the image as a Runpod Serverless endpoint (queue-based, scale-to-zero,
24 GB GPU pool is sufficient). Set `--endpoint-id` or `REFMOD_ENDPOINT_ID` in
the client when calling your endpoint.

## Local call

```bash
export RUNPOD_API_KEY=...   # never commit this
# or, on macOS, store it in the Keychain once:
# security add-generic-password -a "$USER" -s refmod-runpod-api-key -w

python3 call_refmod.py \
  ./photos \
  --dest ./outputs \
  --name my_reference
```

`call_refmod.py` base64-encodes the images, submits a `/run` job (automatically
switching to `/runsync?wait=570000` when the payload exceeds the 10 MB `/run`
limit, e.g. several full-size PNGs), polls until complete, verifies the
SHA-256, and writes the `.safetensors` atomically to `--dest` (a directory, or
an explicit `.safetensors` path).

Inputs may be image files or directories. Images are sorted by filename and
capped by `max_items` (default 8), matching the workflow's folder loader.
3–5 clear photos of the same person are recommended.

### Parameters

Every widget in the workflow is available as a request parameter. Defaults are
the workflow's saved values. Pass them with `--param key=value` (repeatable) or
`--params-json '{"key":"value"}'`:

| Parameter | Default | Notes |
|---|---|---|
| `name` | timestamp `refmod_...` | output name |
| `mode` | `"Full Reference"` | or `"Compressed Reference"` (legacy: `encode` / `training`) |
| `concept_type` | `"identity"` | `identity`, `pose_motion`, `clothing`, `background`, `style`, `generic`, … |
| `extraction_preset` | `"manual"` | `identity_encode`, `style_experimental`, `motion_sequence` override mode/grid/steps |
| `background_retention` | `0.0` | accepted; requires masks (not exposed) |
| `ref_resolution` | `1024` | short-edge target, 256–2048, multiple of 64 |
| `pool_h`, `pool_w` | `16`, `16` | Compressed Reference grid (even, 2–64) |
| `latent_frames` | `16` | per-video limit; images use 1 |
| `identity` | `0` | Refinement Steps in Compressed Reference; default 500 when mode is training |
| `merge` | `false` | Compressed Reference: one shared consensus latent |
| `motion_only` | `false` | video-only; ignored for images / Full Reference |
| `multiplier` | `1` | repeat latent along time |
| `max_tokens` | `16384` | 0 disables the token cap |
| `budget_policy` | `"error"` | `error` or `truncate` |
| `description` | `""` | stored in RefMod metadata |
| `filename_prefix` | `""` | prefixed to output/metadata name |
| `subfolder` | `"people"` | returned in metadata (Save node path) |
| `max_items` | `8` | max images accepted |
| `max_frames` | `2` | video-only; accepted for parity |
| `max_edge` | `1536` | FolderLoader longest-edge pre-resize |

Image input can be `images` / `images_base64` (list of base64 strings, data
URLs, or `{filename, data_base64}` objects) or `image_urls` (hosted URLs).

Response: JSON with `filename`, `size`, `sha256`, `tokens`, `kind`,
`latent_shape`, `source_shape`, and `data_base64` (the `.safetensors` bytes).

### Sending photos directly with a JSON request

```bash
curl -X POST https://api.runpod.ai/v2/<endpoint-id>/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input":{"name":"my_ref","images":["<base64>","<base64>"]}}'
```

Then poll `GET /status/<job_id>`; the result is kept for 30 minutes.

## Rebuilds

Push a change to `Dockerfile` or `handler.py` on `main`; GitHub Actions builds
and pushes `ghcr.io/<owner>/refmod-serverless:latest`. The endpoint pulls
`:latest` on a new worker, so restart/redeploy or wait for scale-to-zero and a
new cold start to pick up a new image.
