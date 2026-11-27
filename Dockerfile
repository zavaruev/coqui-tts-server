FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python dependencies.
# IMPORTANT: requirements.txt pins transformers to 4.x — 5.x drops support for
# PyTorch < 2.6 ("Disabling PyTorch"), and XTTS v2 then fails to load on the
# torch 2.1 base image. Torch is already provided by the image (CUDA build);
# do not reinstall it.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY server.py ./
# yo_restore is imported by server.py: omitting this COPY makes the container
# crash-loop at startup.
COPY yo_restore.py ./
COPY num2ru.py ./
COPY warmup.py ./

ENV PORT=5051
EXPOSE 5051

CMD ["python", "server.py"]
