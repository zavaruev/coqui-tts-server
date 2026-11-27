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

    # Test synthesis
    test_text = "Привет, это проверка синтеза речи."
    t1 = time.time()
    wav = model.tts(text=test_text, speaker_wav=None, language="ru")
    t2 = time.time()
    logger.info(f"Тестовый синтез '{test_text}' выполнен за {t2 - t1:.1f} с")
    logger.info(f"Прогрев завершён всего за {time.time() - t0:.1f} с")


if __name__ == "__main__":
    main()