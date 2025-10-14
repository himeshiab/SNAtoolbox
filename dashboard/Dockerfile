# Use a lightweight Python base image
FROM python:3.10-slim

# Set working directory inside container
WORKDIR /app

# Copy only requirement list first for caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the app code
COPY . .

# Expose Dash's default port
EXPOSE 8050

# Default environment variables (can be overridden)
ENV PORT=8050
ENV HOST=0.0.0.0

# Run the app
CMD ["python", "app.py"]
