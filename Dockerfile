FROM nvidia/cuda:12.5.1-devel-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends make g++ python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /course
COPY . .
CMD ["make", "cpu-test", "python-test"]
