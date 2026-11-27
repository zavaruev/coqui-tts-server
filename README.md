# coqui-tts-server

An OpenAI-compatible HTTP text-to-speech server built around **Coqui XTTS v2**.
It exposes a normal whole-file endpoint and a streaming PCM endpoint, shares one
in-process PCM cache between them, and prepares Russian text before synthesis:
the letter `ё` is restored and numerals are spelled out with case agreement.

The service is standalone. It was written for a voice gateway, but it has no
code dependency on one — callers only need an HTTP client.

## Requirements

- Docker Engine with the Compose plugin.
- An NVIDIA GPU and the NVIDIA container toolkit (`device_ids: ['0']` in the
  compose file passes the first visible GPU through).
- Acceptance of the upstream Coqui XTTS model terms. Set `COQUI_TOS_AGREED=1`
  in `.env` before the first start; the model cannot be downloaded otherwise.

No model weights, voice samples or credentials are included in this repository.

## Build the image

The compose file builds the image itself, but the tag is also used by other
local services (the Silero TTS image is `FROM coqui-tts:latest`), so build and
keep the exact tag when preparing those images:

```sh
docker build -t coqui-tts:latest .
```

## Run

```sh
cp .env.example .env
mkdir -p models voices
docker compose up -d
```

The API listens on `http://localhost:5051` by default (`PORT` in `.env`).
`./models` is the XTTS download cache; `./voices` optionally holds custom
speaker files named `<voice>.wav`, `<voice>.mp3` or `<voice>.flac`.

On the **first start** the container downloads the multilingual XTTS v2 model
into `./models` (~1.7 GB). This takes several minutes on a normal connection;
the health check allows a 180 s startup window. Later starts load the cached
model. `warmup.py` is a standalone helper that loads the model and synthesizes
one short test sentence if you want to prime a GPU outside the server.

```sh
curl -fsS http://localhost:5051/health
# {"status":"ok","model":"xtts_v2","device":"cuda","pcm_cache":0}
```

### Two instances

The compose file starts one container on host GPU `0`. To run a second
instance on the next GPU, copy this directory into a separate Compose project
and change three values in its `docker-compose.yml`: set
`deploy.resources.reservations.devices[0].device_ids` to `['1']`, set `PORT`
(and the matching value in that project's `.env`) to a free host port, and
rename `container_name`, for example `coqui-tts-2`. Keep
`CUDA_VISIBLE_DEVICES=0` unchanged — `device_ids` selects the host GPU, and
the container sees only that GPU as index 0. Each project keeps its own
`./models` cache directory.

## REST API

### `POST /v1/audio/speech`

Synthesize the whole text and return one audio file.

```json
{
  "input": "Включи свет в гостиной.",
  "voice": "alloy",
  "model": "tts-1",
  "response_format": "mp3",
  "speed": 1.0
}
```

- `voice` may name a built-in XTTS speaker (a space in the name is significant),
  a file in `/voices`, or an OpenAI alias. An unknown name falls back to the
  model's default built-in speaker and is logged; it is not an error.
- `response_format` is `mp3` (default) or `wav`.
- `speed` is optional and clamped to 0.5–2.0. It is passed to
  `Xtts.inference(speed=...)`; omitting it keeps the neutral rate of 1.0.

The response is `audio/mpeg` or `audio/wav` with a `Content-Disposition` header.

```sh
curl -sS -X POST http://localhost:5051/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Включи свет.","voice":"alloy","response_format":"mp3"}' \
  -o speech.mp3
```

### `POST /v1/audio/speech/stream`

The same request body, but the response is **always raw `s16le` mono PCM at
22050 Hz** — `response_format` is ignored. The `X-Sample-Rate: 22050` header is
sent with the initial response, **before the first audio byte**, together with
`X-Sample-Format: s16le mono`. Clients must read that header rather than guess
the rate: guessing would change the pitch of the reply.

The server returns the first audio chunk as soon as XTTS produces it, so a long
sentence starts playing before synthesis has finished. A client should buffer
about 5.5 seconds (two chunks) before handing audio to a slow consumer.

- A voice name that matches a file in /voices is not supported on this
  endpoint (its latents would need precomputation): it answers HTTP 400 so the
  client can fall back to the whole-file endpoint.
- A voice name not found in /voices falls back to the built-in default and
  streams normally; built-in speakers always work.
- Complete results are cached (LRU, 128 entries) and shared with the whole-file
  endpoint. A truncated synthesis is never cached.

```sh
curl -sS -N -D - -X POST http://localhost:5051/v1/audio/speech/stream \
  -H 'Content-Type: application/json' \
  -d '{"input":"Какая сегодня погода?"}' -o speech.pcm
```

### Other endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, model device and PCM cache size. No authentication. |
| `GET /v1/models` | The two ids returned by this endpoint (`tts-1`, `tts-1-hd`); requests ignore the `model` field. |

## Text preparation

Both endpoints apply the same two steps **before** synthesis:

1. `yo_restore.py` restores the Russian letter `ё` from unambiguous
   whitelisted spellings and strips U+0301 combining accents. Its dictionary
   contains only words with one possible reading, so homographs are untouched.
2. `num2ru.py` spells out numerals, inflects them to agree with the following
   noun, and turns `°`, `%` and `м/с` into words (TTS engines silently drop
   those symbols). Dates, clock times, IP addresses and versions are handled
   explicitly.

Both modules have self-tests: run `python yo_restore.py` and
`python num2ru.py` from the repository root.

## Configuration

All deployment values live in `.env`; the compose file uses no absolute host
paths beyond the two project mounts.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5051` | HTTP port, published and used by the health check. |
| `COQUI_TOS_AGREED` | `1` in `.env.example` | Required to download the XTTS model. |
| `CUDA_VISIBLE_DEVICES` | `0` (compose) | Fixed inside the container; the host GPU is chosen by `device_ids`. |

`LD_LIBRARY_PATH` is set in the compose file because the base PyTorch image
keeps `libcudart` in `/opt/conda/lib`, outside the default loader path.

## License

Dual-licensed under [GNU AGPL v3 or later](LICENSE) or a paid
[Commercial License](COMMERCIAL-LICENSE.md). Pick the one that fits your use.
