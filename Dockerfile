# # Use an official Python runtime as a parent image
# FROM python:3.9

# # Install system dependencies
# RUN apt-get update && \
#     apt-get install -y --no-install-recommends \
#     libgl1 \
#     libglib2.0-0 \
#     && rm -rf /var/lib/apt/lists/*

# # Set the working directory
# WORKDIR /app

# # Copy application files
# COPY . /app

# # Install dependencies
# RUN pip install --no-cache-dir -r requirements.txt

# # Expose port 5000
# EXPOSE 5000

# # Set environment variables
# ENV FLASK_APP=app.py
# ENV FLASK_ENV=production

# # Run Gunicorn WSGI server with 4 worker processes
# CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]

FROM python:3.9

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    wget \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Create directories for model storage
RUN mkdir -p /root/.EasyOCR/model && \
    mkdir -p /root/.config/Ultralytics

# Set environment variables for model storage
ENV YOLO_CONFIG_DIR=/root/.config/Ultralytics
ENV EASYOCR_MODULE_PATH=/root/.EasyOCR

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download models during build (optional)
RUN python -c "from easyocr import Reader; Reader(['th'], download_enabled=True)"

EXPOSE 5000

# Run with 1 worker initially (can increase after testing)
CMD ["gunicorn", "-w", "1", "--timeout", "120", "-b", "0.0.0.0:5000", "app:app"]