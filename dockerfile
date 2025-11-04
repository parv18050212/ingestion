# [FIX 1] Use a CUDA 12.1 base image, which matches PyTorch's conda package
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

# ---- System dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget git curl ca-certificates build-essential \
    poppler-utils libsm6 libxext6 libxrender-dev pkg-config \
    libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# ---- Miniconda installation ----
ENV CONDA_DIR=/opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p $CONDA_DIR && \
    rm /tmp/miniconda.sh
ENV PATH=$CONDA_DIR/bin:$PATH

# [FIX] Accept Anaconda ToS non-interactively before creating env
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    
# ---- Conda env creation ----
RUN conda create -y -n ai_tutor python=3.10
SHELL ["conda", "run", "-n", "ai_tutor", "/bin/bash", "-lc"]

# We will install rdkit, pytorch, and cuda here.
RUN conda install -y -c conda-forge -c pytorch -c nvidia \
    rdkit \
    pytorch \
    torchvision \
    torchaudio \
    pytorch-cuda=12.1

RUN pip install --upgrade pip 

# [FIX 5] Install molscribe separately with --no-dependencies
# This forces it to use the PyTorch and RDKit we just installed 
# with Conda, preventing the 20-minute re-download.
RUN pip install molscribe --no-dependencies
RUN pip install requests pdfplumber pdf2image Pillow google-cloud-vision supabase google-generativeai langchain python-dotenv scikit-learn

# ---- Copy project ----
    
WORKDIR /app
COPY . /app

ENV PYTHONUNBUFFERED=1
CMD ["python", "ingest_full_pipeline_final.py"]

