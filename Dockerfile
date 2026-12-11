FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy pandas scipy scikit-learn lightgbm joblib requests fastapi uvicorn openpyxl
COPY src/ src/
COPY app/ app/
COPY models/hi_bundle_nwp.joblib models/hi_bundle_nwp.joblib
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
