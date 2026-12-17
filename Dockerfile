# Patient Data Agent image: runs the app (ECS) and the training script (SageMaker training job).
# Data, models and the document index are not baked in: with DATA_SOURCE=s3 the app downloads them from the
# bucket at startup, so the image only holds code and libraries.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml app.py ./
COPY scripts/train.py ./scripts/train.py
COPY patient_data_agent ./patient_data_agent
RUN pip install --no-cache-dir --no-deps .

ENV DATA_SOURCE=s3 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PYTHONUNBUFFERED=1
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
