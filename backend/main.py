from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .model_loader import load_model
from .prediction import predict_image
from .preprocessing import ImageInputError, preprocess_image

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, config, device = load_model()
    app.state.model = model
    app.state.model_config = config
    app.state.device = device
    yield


app = FastAPI(title="DeepFusionNet AI Detector API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("DEEPFUSION_CORS_ORIGINS", DEFAULT_ORIGINS).split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(app.state.device),
        "model": app.state.model_config["model_name"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), gradcam: bool = True):
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image uploads must be 12 MB or smaller.")
    try:
        image_tensor, image_format, display_image = preprocess_image(content)
    except ImageInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result = await run_in_threadpool(
        predict_image,
        app.state.model,
        image_tensor,
        float(app.state.model_config["threshold"]),
        display_image,
        gradcam,
    )
    result["image_format"] = image_format
    return result