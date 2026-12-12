FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1 \
    libxcb1 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY contract ./contract
COPY src ./src
COPY weights ./weights

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]

# How to build docker image:
# docker will create an image named "tagyourmoves-court-keypoints-mapper" and tells that the '.' (current) directory is the working space for the image
#   docker build -t tagyourmoves-court-keypoints-mapper .

# How to run docker container:
# docker will create a copy of the image (container) that will be removed automatically afterwards, docker will create a volume (two side tunnel between current dir - PWD in windows and /app in the linux) every change in one of them will occur in the other.
# we specify the name of the image we want to create the container from, then we run the server with hot reload.
#   docker run --rm -p 8005:8000 -v "${PWD}:/app" -e PYTHONPATH=/app tagyourmoves-court-keypoints-mapper uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# if you want to run on GPU - you need to tell docker to use the GPU.. notice you must have "nvidia-container-toolkit" check this by running "docker run --rm --gpus all ubuntu nvidia-smi"
#   docker run --rm --gpus all -p 8005:8000 -v "${PWD}:/app" -e PYTHONPATH=/app tagyourmoves-court-keypoints-mapper uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
# in afeka VM
#   sudo docker run --rm --runtime=nvidia --gpus all -p 8005:8000 -v "${PWD}:/app" -e PYTHONPATH=/app tagyourmoves-court-keypoints-mapper uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
