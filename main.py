import io
import os
import time
import uuid
import torch
import numpy as np
from PIL import Image
from typing import List, Optional

import chromadb
from chromadb.config import Settings

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from threading import RLock
from transformers import CLIPProcessor, CLIPModel


#############################
# Configuration
#############################
APP_TITLE = "CLIP Vector Search API"
MODEL_NAME = "openai/clip-vit-large-patch14"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Directories
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma")
CHROMA_COLLECTION = "gallery_images"

os.makedirs(CHROMA_DIR, exist_ok=True)

#############################
# Initialize ChromaDB
#############################
chroma_client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=Settings(anonymized_telemetry=False)
)
collection = chroma_client.get_or_create_collection(
    name=CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"}
)

#############################
# FastAPI setup
#############################
app = FastAPI(title=APP_TITLE)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_index_lock = RLock()

#############################
# Model utilities
#############################
clip_model: Optional[CLIPModel] = None
clip_processor: Optional[CLIPProcessor] = None


def _load_model_once():
    global clip_model, clip_processor
    if clip_model is None or clip_processor is None:
        clip_model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
        clip_model.eval()
        clip_processor = CLIPProcessor.from_pretrained(MODEL_NAME)


def _image_to_embedding(img: Image.Image) -> np.ndarray:
    _load_model_once()
    with torch.no_grad():
        inputs = clip_processor(images=img, return_tensors="pt").to(DEVICE)
        feats = clip_model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.detach().cpu().numpy()[0].astype(np.float32)


def _texts_to_embeddings(texts: List[str]) -> np.ndarray:
    _load_model_once()
    with torch.no_grad():
        inputs = clip_processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        feats = clip_model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.detach().cpu().numpy().astype(np.float32)


#############################
# API Schemas
#############################
class IndexRequest(BaseModel):
    filename: str
    image_bytes: Optional[bytes] = None
    embedding: Optional[List[float]] = None


class DeleteByFilenameRequest(BaseModel):
    filename: str


class SearchResult(BaseModel):
    image_id: str
    filename: str
    score: float


class SearchResponse(BaseModel):
    query: str
    total_images: int
    returned: int
    results: List[SearchResult]
    elapsed_ms: int


#############################
# Startup
#############################
@app.on_event("startup")
async def _on_startup():
    _load_model_once()


#############################
# Health
#############################
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model": MODEL_NAME,
        "indexed": collection.count(),
    }


#############################
# Upload endpoint (no file storage)
#############################
@app.post("/upload", response_model=dict)
async def upload_image(file: UploadFile = File(...)):
    """
    Uploads an image file, computes its embedding, and indexes it.
    The image itself is NOT saved to disk — only filename + embedding are stored.
    """
    start = time.time()
    contents = await file.read()

    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    vec = await run_in_threadpool(_image_to_embedding, img)
    image_id = uuid.uuid4().hex

    with _index_lock:
        collection.add(
            ids=[image_id],
            embeddings=[vec.tolist()],
            metadatas=[{"filename": file.filename}]
        )

    elapsed = int((time.time() - start) * 1000)
    return {"uploaded": file.filename, "image_id": image_id, "elapsed_ms": elapsed}

#############################
# Delete by filename
#############################
@app.delete("/delete_by_filename", response_model=dict)
async def delete_by_filename(req: DeleteByFilenameRequest):
    """Delete all embeddings associated with a filename (metadata only)."""
    with _index_lock:
        # Only request metadatas — ids are returned automatically
        data = collection.get(include=["metadatas"])
        if not data or not data.get("metadatas"):
            raise HTTPException(404, "No indexed images found")

        # Match all items by filename
        to_delete = [
            img_id for img_id, md in zip(data["ids"], data["metadatas"])
            if md and md.get("filename") == req.filename
        ]
        if not to_delete:
            raise HTTPException(404, f"Filename '{req.filename}' not found in collection")

        collection.delete(ids=to_delete)

    return {"deleted_filenames": [req.filename], "removed_from_chroma": len(to_delete)}


#############################
# Text Search
#############################
@app.get("/search", response_model=SearchResponse)
async def search(
    q: str = Query(..., description="Text query for image similarity"),
    offset: int = Query(0, ge=0),
    limit: int = Query(0, ge=0, description="If 0, return all images"),
):
    start = time.time()
    q_emb = await run_in_threadpool(_texts_to_embeddings, [q])
    q_emb = q_emb[0].tolist()

    total = collection.count()
    fetch_n = total if limit == 0 else min(total, offset + limit)
    if fetch_n == 0:
        raise HTTPException(404, "No indexed images found")

    res = collection.query(
        query_embeddings=[q_emb],
        n_results=fetch_n,
        include=["metadatas", "distances"]
    )

    ids = res.get("ids", [[]])[0]
    mds = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    scores = [1 - float(d) for d in dists]

    sel = slice(offset, None if limit == 0 else offset + limit)
    results = [
        SearchResult(
            image_id=_id,
            filename=md.get("filename"),
            score=float(sc),
        )
        for _id, md, sc in list(zip(ids, mds, scores))[sel]
    ]

    elapsed = int((time.time() - start) * 1000)
    return SearchResponse(
        query=q,
        total_images=total,
        returned=len(results),
        results=results,
        elapsed_ms=elapsed,
    )
