from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from backend.image_input import FORMATS, MAX_BYTES, decode_image
from backend.inference import GradCAMError, InferenceService

frontend = Path(__file__).resolve().parents[1] / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    app.state.inference = InferenceService()
    yield


app = FastAPI(title="Chest X-ray Grad-CAM", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=frontend), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(frontend / "index.html")


@app.get("/api/status")
def status(request: Request):
    inference = request.app.state.inference
    return {"status": "ok", "model_ready": inference.ready, "model_version": inference.version}


@app.post("/api/predict", responses={503: {"description": "Model unavailable"}})
async def predict(request: Request):
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    payload = bytearray()
    try:
        async for chunk in request.stream():
            if len(payload) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Ảnh vượt quá giới hạn 10 MiB.")
            payload.extend(chunk)
    except ClientDisconnect as exc:
        raise HTTPException(400, "Tải ảnh lên bị gián đoạn.") from exc

    if media_type not in FORMATS:
        raise HTTPException(415, "Chỉ chấp nhận ảnh JPEG hoặc PNG.")

    try:
        image = await run_in_threadpool(decode_image, payload, media_type)
        with image:
            inference = request.app.state.inference
            if not inference.ready:
                return JSONResponse(
                    status_code=503,
                    content={"code": "model_unavailable", "image_valid": True},
                    headers={"Cache-Control": "no-store"},
                )
            result = await run_in_threadpool(inference.predict, image)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except HTTPException:
        raise
    except GradCAMError:
        return JSONResponse(
            status_code=500,
            content={"code": "gradcam_failed", "detail": "Không thể hoàn tất dự đoán và tạo Grad-CAM cho ảnh này."},
            headers={"Cache-Control": "no-store"},
        )
    except Exception as exc:
        raise HTTPException(500, "Không thể xử lý ảnh.") from exc
