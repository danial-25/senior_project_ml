FROM python:3.10.18

WORKDIR /app

# Copy project files
COPY . .

# Install system dependencies (optional but good for PIL, numpy, torch)
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# (Optional) Pre-download model to avoid cold-start delay
# You can change this model name to whatever you’re using
RUN python -c "from transformers import CLIPModel, CLIPProcessor; \
    CLIPModel.from_pretrained('openai/clip-vit-base-patch32', cache_dir='./models'); \
    CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32', cache_dir='./models')"

# Expose port 8000 for FastAPI
EXPOSE 8000

# Start FastAPI app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
