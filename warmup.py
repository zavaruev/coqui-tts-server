"""Warm up the model when the container starts: load XTTS v2 into GPU memory
and run a short test synthesis so the first real request is not delayed."""
import logging
import sys
import time

from TTS.api import TTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("coqui-warmup")

DEVICE = "cuda"


def main():
    logger.info("Начинаю прогрев XTTS v2 на GPU...")
    t0 = time.time()

    # Load the model onto the GPU
    model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)
    logger.info(f"Модель загружена на GPU за {time.time() - t0:.1f} с")

    # XTTS needs either speaker= (a built-in latent voice) or speaker_wav=.
    # Resolve a built-in speaker exactly as load_tts() does: api.TTS.speakers
    # is broken in Coqui 0.22, so read the Xtts speaker_manager directly.
    try:
        sm = model.synthesizer.tts_model.speaker_manager
        names = list((getattr(sm, "speakers", None) or {}).keys())
    except Exception:
        names = []
    if not names:
        raise RuntimeError(
            "The model exposes no built-in speaker; pass speaker_wav= a voice file"
        )
    speaker = names[0]

    # Test synthesis
    test_text = "Привет, это проверка синтеза речи."
    t1 = time.time()
    wav = model.tts(text=test_text, speaker=speaker, language="ru")
    t2 = time.time()
    logger.info(f"Тестовый синтез '{test_text}' выполнен за {t2 - t1:.1f} с")
    logger.info(f"Прогрев завершён всего за {time.time() - t0:.1f} с")


if __name__ == "__main__":
    main()