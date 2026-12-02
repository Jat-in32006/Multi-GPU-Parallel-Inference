# UNTESTED: written without Docker or GPU access.  You must choose a base image that already contains Python and the CUDA build of
# PyTorch (an image whose CUDA version matches the machine's driver); no default is given on purpose.
#   docker build -f docker/Dockerfile --build-arg BASE_IMAGE=<cuda-pytorch-image> -t mgpu .
#   docker run --gpus all --ipc=host -p 8000:8000 -e MGPU_TOKEN=<long-random-secret> -e AUTOPILOT=1 -v "$PWD/results:/app/results" mgpu   # AUTOPILOT=1: hands-free
# The container binds 0.0.0.0, so MGPU_TOKEN is REQUIRED (the job endpoint starts processes; never expose it without a token).
FROM node:22-slim AS web
WORKDIR /w
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /app
COPY requirements.txt requirements-server.txt ./
# torch comes from the base image; install the rest
RUN grep -v '^torch$' requirements.txt > /tmp/req.txt && pip install --no-cache-dir -r /tmp/req.txt -r requirements-server.txt
COPY . .
COPY --from=web /w/dist /app/frontend/dist
EXPOSE 8000
# AUTOPILOT=1 makes the container run the whole programme by itself on start (resuming after a restart) and keep the dashboard up.
CMD ["bash", "-c", "[ -n \"$MGPU_TOKEN\" ] || { echo 'Set MGPU_TOKEN before starting (see docker/Dockerfile)'; exit 1; }; if [ \"${AUTOPILOT:-0}\" = 1 ]; then exec python bench/autopilot.py --serve --host 0.0.0.0 --port 8000 --resume; else exec python -m uvicorn server.app:app --host 0.0.0.0 --port 8000; fi"]
