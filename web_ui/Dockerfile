FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY web_ui ./web_ui

EXPOSE 8080

CMD ["uvicorn", "web_ui.app:app", "--host", "0.0.0.0", "--port", "8080"]
