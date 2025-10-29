FROM python:3.10.18

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

# Pre-download model (optional)
RUN python -c "from transformers import CLIPModel, CLIPProcessor; \
    CLIPModel.from_pretrained('openai/clip-vit-base-patch32', cache_dir='./models'); \
    CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32', cache_dir='./models')"

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
