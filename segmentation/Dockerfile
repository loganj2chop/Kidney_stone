FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt

# networks/ holds the model code, best_model_renamed.pth and modality_embeddings.pkl
COPY networks ./networks
COPY prep_to_segment.py to_segment.py class_Segment_Kidneys.py run_segment.sh ./

# Mount the folder holding your NIfTIs here:  -v /your/nifti:/data
ENV NIFTI_DIR=/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

ENTRYPOINT ["bash", "/app/run_segment.sh"]