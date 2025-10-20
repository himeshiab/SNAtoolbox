FROM python:3.10-slim

# Environment configuration
ENV PYTHONUNBUFFERED=1 \
    FLASK_ENV=production \
    PORT=8080 \
    MPLBACKEND=Agg

# Set working directory inside container
WORKDIR /app

# --- Install dependencies (cached layer) ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Copy application code ---
COPY . /app

# --- Expose Flask/Dash port ---
EXPOSE 8080

# --- Default command ---
CMD ["python", "run.py"]
