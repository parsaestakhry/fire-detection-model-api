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


@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = 0.25):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image")

    results = model.predict(image, conf=conf, stream=False)
    result = results[0] # type: ignore

    detections = []
    for box in result.boxes: # type: ignore
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append(
            {
                "class_id": int(box.cls[0]),
                "class_name": model.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )

    return JSONResponse({"detections": detections, "count": len(detections)})
