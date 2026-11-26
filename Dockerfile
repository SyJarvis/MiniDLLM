FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir torch==2.10.0+cu130 --index-url https://download.pytorch.org/whl/cu130 \
    && /opt/venv/bin/pip install --no-cache-dir transformers==4.57.1 pyarrow==25.0.1 --index-url https://pypi.org/simple

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /home/runke/MiniDLLM
