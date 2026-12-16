FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 USE_TF=0
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY app app
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
