FROM python:3.11-slim

# QuantLib requires build tools and headers on Debian.
RUN apt-get update && apt-get install -y \
    build-essential \
    libquantlib0-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "hedge.main:app", "--host", "0.0.0.0", "--port", "8000"]
