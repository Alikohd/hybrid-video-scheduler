FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# предобученная модель детекции объектов YOLOX-S, лицензия Apache-2.0;
# без доступа к GitHub файл кладётся в каталог сборки: --build-arg MODEL_URL=yolox_s.onnx
ARG MODEL_URL=https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
ADD ${MODEL_URL} /models/yolox_s.onnx
RUN echo "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063  /models/yolox_s.onnx" | sha256sum -c -

WORKDIR /app
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements.txt
COPY hvs ./hvs

ENV PYTHONUNBUFFERED=1
