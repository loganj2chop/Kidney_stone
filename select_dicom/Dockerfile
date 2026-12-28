FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY filter_dicom_csv.py diagnose_filters.py run_filter.sh ./

# Mount the folder holding your tag CSV here:  -v /your/folder:/data
ENV DIR=/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

ENTRYPOINT ["bash", "/app/run_filter.sh"]