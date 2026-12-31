FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 TZ=Asia/Kolkata
WORKDIR /app
COPY requirements.txt .
# nvidia-nccl is a 400 MB GPU library this app doesn't need
RUN pip install --no-cache-dir -r requirements.txt && pip uninstall -y nvidia-nccl-cu12
COPY *.py rule_model.pkl teen_model.pkl ./
COPY templates ./templates
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]