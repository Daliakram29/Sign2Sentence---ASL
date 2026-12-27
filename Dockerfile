FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 libsndfile1 espeak-ng && rm -rf /var/lib/apt/lists/*
COPY requirements_api.txt .
RUN python -m pip install torch --index-url https://download.pytorch.org/whl/cpu && python -m pip install -r requirements_api.txt
COPY training/ training/
RUN python -c "from training.extract_landmarks import MODEL_URLS, ensure_models; MODEL_URLS.pop('face_landmarker.task', None); ensure_models()"
COPY *.py word_accuracy.json ./
COPY web/ web/
RUN python -c "import cv2, mediapipe, live_server, live_demo; from training.extract_landmarks import make_landmarkers; h,p,_=make_landmarkers(use_face=False); h.close(); p.close()"
# Accept the original private checkpoint only when included in a local build.
RUN --mount=type=bind,source=.,target=/source \
    if [ -f /source/recognizer_150_final.pt ]; then \
      echo "010094ea26d38e9f5a01c12c9f3211c40d6a3237dfa8c3e2aac321997b9493f3  /source/recognizer_150_final.pt" | sha256sum -c - && \
      cp /source/recognizer_150_final.pt /app/; \
    fi
CMD ["python", "railway_start.py"]
