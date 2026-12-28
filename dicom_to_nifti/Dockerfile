FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
# Prebuilt packages only: stops with a clear error instead of trying to
# compile GDCM or SimpleITK from source
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt

COPY dicom_to_nifti.py .

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "/app/dicom_to_nifti.py"]