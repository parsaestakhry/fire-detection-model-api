import io
import os
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = "./models/best.pt"
OUTPUT_DIR = "predictions"
os.makedirs(OUTPUT_DIR, exist_ok=True)

model = None  # populated in lifespan


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- startup ----
    global model
    model = YOLO("./models/best.pt")

    # warm up the model so the first real request isn't slow
    dummy = np.zeros((640, 640, 3), dtype="uint8")
    model.predict(dummy, stream=False, verbose=False)

    yield

    # ---- shutdown ----
    print("Shutting down...")


app = FastAPI(title="Yolo Inference API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = 0.05):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")

    assert model is not None
    results = model.predict(image, conf=conf, stream=False, verbose=False)
    result = results[0]  # type: ignore

    # unique id for this request, used for both the image and json filenames
    image_id = str(uuid.uuid4())
    annotated_path = os.path.join(OUTPUT_DIR, f"{image_id}.jpg")
    json_path = os.path.join(OUTPUT_DIR, f"{image_id}.json")

    # ---- save annotated image (with boxes drawn) ----
    annotated_array = result.plot()  # type: ignore # returns BGR numpy array
    Image.fromarray(annotated_array[..., ::-1]).save(annotated_path)  # BGR -> RGB

    # ---- build detections list ----
    detections = []
    for box in result.boxes:  # type: ignore
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append(
            {
                "class_id": int(box.cls[0]),
                "class_name": model.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )

    record = {
        "image_id": image_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": file.filename,
        "conf_threshold": conf,
        "annotated_image_path": annotated_path,
        "detections": detections,
        "count": len(detections),
    }

    # ---- save detection metadata as json ----
    with open(json_path, "w") as f:
        json.dump(record, f, indent=2)

    return JSONResponse(record)


@app.get("/predictions/{image_id}")
def get_prediction_image(image_id: str):
    """Fetch the annotated image for a given prediction by id."""
    path = os.path.join(OUTPUT_DIR, f"{image_id}.jpg")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/predictions/{image_id}/metadata")
def get_prediction_metadata(image_id: str):
    """Fetch the saved detection JSON for a given prediction by id."""
    path = os.path.join(OUTPUT_DIR, f"{image_id}.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Not found")
    with open(path) as f:
        return json.load(f)
