from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from ultralytics import YOLO
import io

app = FastAPI(title="Yolo Inference API")

model = YOLO("models/best.pt")


@app.on_event("startup")
def warmup():
    import numpy as np

    dummy = np.zeros((640, 640, 3), dtype="uint8")
    model.predict(dummy, stream=False)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def read_root():
    return {"hello": "World"}
