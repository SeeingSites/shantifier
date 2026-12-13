# Shantifier: one image with everything the pipeline needs.
#
#   docker build -t shantifier .
#   docker run --rm -v "$PWD:/work" -v "$HOME/.cache/shantifier:/cache" shantifier "https://www.youtube.com/watch?v=..."
#
# Add `--gpus all` to use an NVIDIA GPU for Demucs and Whisper.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ffmpeg fluidsynth musescore-general-soundfont-lossless fluid-soundfont-gm rubberband-cli \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY pyproject.toml README.md ./
COPY shantifier ./shantifier
COPY tools ./tools
RUN pip install --no-cache-dir --no-deps .

ENV SHANTIFIER_SOUNDFONT=/usr/share/sounds/sf2/MuseScore_General_Full.sf2 SHANTIFIER_HOME=/cache \
    XDG_CACHE_HOME=/cache TORCH_HOME=/cache/torch HF_HOME=/cache/huggingface NUMBA_CACHE_DIR=/cache/numba
WORKDIR /work
ENTRYPOINT ["shantify"]
CMD ["--help"]
