FROM python:3.9-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.110.0 \
    uvicorn==0.29.0 \
    scikit-learn==1.4.2 \
    pandas==2.2.2 \
    joblib==1.4.2 \
    numpy==1.26.4

COPY app.py .
COPY my_model ./my_model

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
