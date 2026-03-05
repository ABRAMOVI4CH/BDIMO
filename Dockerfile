FROM python:3.12-slim

# Установим системные зависимости для catboost/lightgbm
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY preprocess.py predict.py ./
COPY model_dept.pkl model_cat.pkl ./

CMD ["python", "predict.py"]