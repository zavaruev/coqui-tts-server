"""OpenAI-compatible TTS server based on Coqui XTTS v2.

Endpoint: POST /v1/audio/speech
Body:     {"input": "text", "voice": "voice_name", "model": "tts-1", "response_format": "mp3", "speed": 0.9}
Response: an audio file (mp3/wav)

Endpoint: POST /v1/audio/speech/stream
Body:     the same; response_format is ignored — the response is always raw s16le mono.
Response: a PCM stream at 22050 Hz. The X-Sample-Rate: 22050 header is sent
          BEFORE the first audio byte. The gateway relay requires that header
          and falls back to the whole-file endpoint when it is absent.

speed (optional, clamped to 0.5..2.0): speech rate. The caller sends it only
for sentences tagged sad/angry -> 0.9 (its emotion-to-speed map); an absent
field means 1.0, i.e. the original behaviour.
"""

import io
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import iterate_in_threadpool
from TTS.api import TTS
from yo_restore import restore_yo
from num2ru import numbers_to_words
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("coqui-tts")

app = FastAPI(title="Coqui TTS Server", version="1.0.0")

tts_model = None
DEFAULT_SPEAKER: str | None = None
BUILTIN_SPEAKERS: set[str] = set()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOICES_DIR = Path("/voices")
DEFAULT_VOICES = {
    "alloy": None,
    "echo": None,
    "fable": None,
    "onyx": None,
    "nova": None,
    "shimmer": None,
}


class SpeechRequest(BaseModel):
    input: str
    voice: str | None = "alloy"
    model: str | None = "tts-1"
    response_format: str | None = "mp3"
    speed: float | None = 1.0


def load_tts():
    global tts_model, DEFAULT_SPEAKER, BUILTIN_SPEAKERS
    logger.info(f"Загружаю XTTS v2 на {DEVICE}...")
    tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True).to(DEVICE)
    # XTTS needs either speaker= (a built-in latent voice) or speaker_wav=.
    # /voices can be empty: name a built-in default speaker, otherwise any
    # request without a voice file fails. The reliable path to the manager is
    # tts_model.synthesizer.tts_model.speaker_manager (see its .speakers property).
    # api.TTS.speakers is broken in 0.22 (it calls .keys() on dict_keys) and
    # always raises AttributeError, so do not use it. The working path is the
    # Xtts manager: a dict of name -> (gpt_cond_latent, speaker_embedding).
    try:
        sm = tts_model.synthesizer.tts_model.speaker_manager
        names = list((getattr(sm, "speakers", None) or {}).keys())
    except Exception:
        names = []
    DEFAULT_SPEAKER = names[0] if names else None
    BUILTIN_SPEAKERS = set(names)
    logger.info(
        "Модель загружена: %d встроенных голосов, дефолт: %s", len(names), DEFAULT_SPEAKER
    )


@app.on_event("startup")
async def startup():
    load_tts()


# --- ONE PCM CACHE SHARED BY BOTH ENDPOINTS ---
#
# The value is ready int16 s16le mono bytes at 22050 Hz — what synthesis
# produced before any encoding. Both endpoints read and fill the same cache:
#   * a streaming miss accumulates chunks and stores them ONLY when the stream
#     reaches the end (a partial result is never cached — a truncated reply
#     must not become permanent);
#   * the whole-file route converts cached PCM -> mp3/wav with sf.write on a
#     hit, and synthesizes then stores PCM on a miss.
# The two routes sound slightly different for the same text (the model is
# non-deterministic, do_sample=True), so cross-use is still a valid reading of
# that text, not a desynchronisation.
#
# The key rounds speed to three decimals: 0.9 and 0.9000001 must not create
# separate entries.
_PCM_CACHE: "OrderedDict[tuple, bytes]" = OrderedDict()
_PCM_CACHE_CAP = 128
_PCM_CACHE_LOCK = threading.Lock()


def _pcm_cache_key(
    text: str, speaker_wav: str | None, speaker_name: str | None, speed: float
) -> tuple:
    return (text, speaker_wav or "", speaker_name or "", round(float(speed), 3), "pcm")


def _pcm_cache_get(key: tuple) -> bytes | None:
    with _PCM_CACHE_LOCK:
        pcm = _PCM_CACHE.get(key)
        if pcm is not None:
            _PCM_CACHE.move_to_end(key)
        return pcm


def _pcm_cache_put(key: tuple, pcm: bytes) -> None:
    with _PCM_CACHE_LOCK:
        _PCM_CACHE[key] = pcm
        _PCM_CACHE.move_to_end(key)
        while len(_PCM_CACHE) > _PCM_CACHE_CAP:
            _PCM_CACHE.popitem(last=False)


def _resolve_voice(voice: str) -> tuple[str | None, str | None]:
    """Resolve a voice name to (speaker_wav, speaker_name) for both endpoints.

    The name may point at a file in /voices, at a built-in speaker of the model
    (for example "Zofija Kendrick" — a space, not an underscore), or at one of
    the OpenAI aliases, in which case the default built-in speaker is used.
    An unknown name does NOT fail: it is logged and falls back to the default,
    exactly as /v1/audio/speech did originally. (None, None) is returned only
    when the model has no built-in speakers at all; the caller then answers 500.
    """
    speaker_wav = None
    if VOICES_DIR.exists():
        for ext in (".wav", ".mp3", ".flac"):
            candidate = VOICES_DIR / f"{voice}{ext}"
            if candidate.exists():
                speaker_wav = str(candidate)
                break

    speaker_name = None
    if speaker_wav is None and voice != "alloy" and voice in BUILTIN_SPEAKERS:
        speaker_name = voice

    if speaker_wav is None and speaker_name is None and voice not in DEFAULT_VOICES:
        logger.warning(f"Голос '{voice}' не найден, использую дефолтный")

    if speaker_wav is None and speaker_name is None:
        speaker_name = DEFAULT_SPEAKER
    return speaker_wav, speaker_name


def _pcm_stream_response(pcm_chunks, *, sample_rate: int = 22050):
    """Stream raw PCM, sending the sample rate before the first audio byte.

    X-Sample-Rate is part of the initial response: the gateway's streaming
    relay reads the rate from it and falls back to the whole-file endpoint
    when the header is absent.

    Synthesis is synchronous and runs in a threadpool: it must not block the
    uvicorn loop, otherwise other requests (including the health check) stall
    while a chunk is generated.
    """
    return StreamingResponse(
        iterate_in_threadpool(pcm_chunks),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(sample_rate),
            "X-Sample-Format": "s16le mono",
            "Cache-Control": "no-store",
        },
    )


def _wav_chunk_to_pcm(chunk) -> bytes:
    """Convert float32 [-1..1] to int16 s16le little-endian bytes.

    `inference_stream` yields CUDA tensors (unlike `inference`, which returns
    numpy on CPU), so `.detach().cpu()` is needed before numpy — otherwise
    `__array__` fails with "can't convert cuda:0 device type tensor to numpy".
    """
    if torch.is_tensor(chunk):
        chunk = chunk.detach().cpu()
    arr = np.clip(np.asarray(chunk, dtype=np.float32), -1.0, 1.0)
    return (arr * 32767.0).astype(np.int16).tobytes()


def synthesize_to_wav(
    text: str,
    speaker_wav: str | None = None,
    speaker: str | None = None,
    language: str = "ru",
    speed: float = 1.0,
) -> np.ndarray:
    """Call Synthesizer directly: api.TTS.tts() accepts `speed` but only
    validates it and never forwards it to the model (TTS 0.22 keeps that
    parameter for Studio models and does not pass **kwargs into Xtts).
    Synthesizer.tts forwards **kwargs to Xtts.synthesize ->
    inference(speed=...), where the rate is actually applied.

    With speed=1.0 no key is added to kwargs, so the path is identical to the
    original: api.TTS.tts() called exactly this method with exactly these args.
    """
    kwargs = {"speed": speed} if speed and speed != 1.0 else {}
    wav = tts_model.synthesizer.tts(
        text=text,
        speaker_name=speaker,
        language_name=language,
        speaker_wav=speaker_wav,
        reference_wav=None,
        style_wav=None,
        style_text=None,
        reference_speaker_name=None,
        split_sentences=True,
        **kwargs,
    )
    return np.array(wav, dtype=np.float32)


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    if not tts_model:
        raise HTTPException(status_code=503, detail="TTS model not loaded")

    text = (req.input or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    # Restore the letter yo BEFORE synthesis: XTTS reads yo as a stressed [o],
    # while ye in text written without yo is often pronounced as [ye].
    # Every replacement is logged so the correction is visible in the log.
    text, yo_changes = restore_yo(text)
    if yo_changes:
        logger.info("yo-restore: %s",
                    "; ".join(f"{a}->{b}" for a, b in yo_changes))

    # Spell out digits BEFORE synthesis: some engines are silent on bare
    # numerals — the same user-reported failure.
    text, num_changes = numbers_to_words(text)
    if num_changes:
        logger.info("num2ru: %s",
                    "; ".join(f"{a}->{b}" for a, b in num_changes))

    voice = req.voice or "alloy"

    # Speech rate: the caller's emotion -> speed mapping (sad/angry -> 0.9)
    # arrives only when it differs from neutral. XTTS applies it in
    # inference(); clamp it to a sane range so a garbage value cannot reach
    # the model.
    speed = max(0.5, min(2.0, float(req.speed))) if req.speed is not None else 1.0

    speaker_wav, speaker_name = _resolve_voice(voice)
    if speaker_wav is None and speaker_name is None:
        raise HTTPException(
            status_code=500,
            detail="Нет ни файла голоса, ни встроенного спикера у модели",
        )

    key = _pcm_cache_key(text, speaker_wav, speaker_name, speed)
    cached = _pcm_cache_get(key)
    t0 = time.time()
    if cached is not None:
        wav = np.frombuffer(cached, dtype=np.int16).astype(np.float32) / 32767.0
        logger.info("cache hit: %d симв -> %.2f с аудио (без синтеза)", len(text), len(wav) / 22050)
    else:
        try:
            wav = synthesize_to_wav(
                text, speaker_wav, speaker=speaker_name, language="ru",
                speed=speed,
            )
            logger.info(
                "Синтез: %d симв. -> %.2f с аудио за %.2f с%s",
                len(text), len(wav) / 22050, time.time() - t0,
                f" (speed {speed:.2f})" if speed != 1.0 else "",
            )
        except Exception as e:
            logger.exception("TTS synthesis failed")
            raise HTTPException(status_code=500, detail=str(e))
        # Store PCM before encoding: the streaming endpoint can then serve the
        # same text without re-synthesizing it (see the _PCM_CACHE comment).
        _pcm_cache_put(key, _wav_chunk_to_pcm(wav))

    fmt = (req.response_format or "mp3").lower()
    buf = io.BytesIO()
    sf.write(buf, wav, 22050, format="WAV" if fmt == "wav" else "MP3")
    buf.seek(0)

    media_type = "audio/mpeg" if fmt == "mp3" else "audio/wav"
    filename = f"speech-{uuid.uuid4().hex[:8]}.{fmt}"

    return StreamingResponse(
        buf,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/v1/audio/speech/stream")
async def speech_stream(req: SpeechRequest):
    """Streaming synthesis for a long sentence.

    Why: on the target GPUs XTTS v2 synthesizes a ~46-character sentence in
    ~9.8 s (RTF 1.14), while inference_stream with chunk=60 delivers its first
    ~2.74 s of audio after ~3.6 s (RTF 1.33 while warming up). The gateway
    buffers a 5.5 s lead (2 chunks) and starts its camera POST while the rest
    is synthesized: first sound in the room ~7.3 s instead of ~9.8 s, and the
    lead covers the gaps between chunks (a chunk every ~3.65 s carries 2.74 s
    of audio; without a lead the sound would break every ~2.7 s).

    Chunks arrive in bursts, not continuously: 2.74 s of audio every 3.65 s,
    so a two-chunk lead is 5.5 s of buffer — enough for ~22 s of audio at
    RTF 1.33 (the buffer drains ~0.9 s per chunk). A longer sentence may end
    with a gap; the gateway logs that instead of hiding it.

    Voice files (/voices/*.wav) are NOT supported on this route: their latents
    would have to be computed in advance, while built-in speakers already have
    them in the speaker manager. We answer 400 and the gateway falls back to
    the whole-file endpoint. The commonly used voice is built in, so this
    path is unaffected.
    """
    if not tts_model:
        raise HTTPException(status_code=503, detail="TTS model not loaded")

    text = (req.input or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    # Restore yo BEFORE synthesis — the same choke point as the whole-file
    # route, so cameras, ESP32 devices and Telegram get identical text.
    text, yo_changes = restore_yo(text)
    if yo_changes:
        logger.info("yo-restore: %s",
                    "; ".join(f"{a}->{b}" for a, b in yo_changes))

    # Spell out digits BEFORE synthesis: some engines drop them silently,
    # which is the same user-reported "squeaky" symptom.
    text, num_changes = numbers_to_words(text)
    if num_changes:
        logger.info("num2ru: %s",
                    "; ".join(f"{a}->{b}" for a, b in num_changes))

    speed = max(0.5, min(2.0, float(req.speed))) if req.speed is not None else 1.0

    voice = req.voice or "alloy"
    speaker_wav, speaker_name = _resolve_voice(voice)
    if speaker_wav is None and speaker_name is None:
        raise HTTPException(
            status_code=500,
            detail="Нет ни файла голоса, ни встроенного спикера у модели",
        )
    if speaker_wav is not None:
        raise HTTPException(
            status_code=400,
            detail="stream supports built-in speakers only (voice file given)",
        )

    key = _pcm_cache_key(text, speaker_wav, speaker_name, speed)
    cached = _pcm_cache_get(key)
    t0 = time.time()

    if cached is not None:
        # Serve the cache in 64 KiB pieces (~1.5 s of audio), not one chunk:
        # the gateway relay starts its camera POST after the lead, and a single
        # large chunk would just mean one extra copy in memory.
        def cached_iter():
            for i in range(0, len(cached), 65536):
                yield cached[i : i + 65536]

        logger.info("stream cache hit: %d симв -> %d байт", len(text), len(cached))
        return _pcm_stream_response(cached_iter())

    # --- cache miss: stream the synthesis ---
    xtts = tts_model.synthesizer.tts_model
    sm = xtts.speaker_manager
    lat = sm.speakers[speaker_name]
    gpt_cond_latent = lat["gpt_cond_latent"].to(xtts.device)
    speaker_embedding = lat["speaker_embedding"].to(xtts.device)

    def synth_iter():
        """Synchronous generator: float32 chunks -> PCM bytes, with timing and
        caching of COMPLETE results only."""
        first_at = None
        acc: list[bytes] = []
        total = 0
        try:
            gen = xtts.inference_stream(
                text, "ru", gpt_cond_latent, speaker_embedding,
                stream_chunk_size=60,
                speed=speed,
            )
            for chunk in gen:
                if first_at is None:
                    first_at = time.time()
                    logger.info("stream: first chunk after %.2f s", first_at - t0)
                pcm = _wav_chunk_to_pcm(chunk)
                acc.append(pcm)
                total += len(pcm)
                yield pcm
        except Exception:
            # If synthesis breaks, chunks already yielded still reach the client,
            # but the partial result is NOT cached — a truncated reply must not
            # become permanent.
            logger.exception(
                "stream synthesis failed after %.2f s of audio — nothing cached",
                total / (22050 * 2),
            )
            return
        if not total:
            return
        dur = total / (22050 * 2)
        took = time.time() - t0
        _pcm_cache_put(key, b"".join(acc))
        logger.info(
            "stream done: %d симв -> %.2f с аудио за %.2f с (rtf %.2f, "
            "first chunk %.2f s)%s",
            len(text), dur, took, (took / dur) if dur else 0.0,
            (first_at - t0) if first_at else 0.0,
            f" (speed {speed:.2f})" if speed != 1.0 else "",
        )

    return _pcm_stream_response(synth_iter())


@app.get("/health")
async def health():
    with _PCM_CACHE_LOCK:
        cache_n = len(_PCM_CACHE)
    return {
        "status": "ok",
        "model": "xtts_v2",
        "device": DEVICE,
        "pcm_cache": cache_n,
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": "tts-1", "object": "model", "owned_by": "coqui"},
            {"id": "tts-1-hd", "object": "model", "owned_by": "coqui"},
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "5051")))