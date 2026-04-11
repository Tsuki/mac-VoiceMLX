"""VoiceMLX STT HTTP API Server

Usage:
    python -m voicemlx.server --model qwen3-asr-0.6b --port 8080
    uvicorn voicemlx.server.main:app --host 0.0.0.0 --port 8080
"""
import argparse
import asyncio
import tempfile
import time
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Literal

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import traceback

# Single thread executor for MLX (Metal is not thread-safe)
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-worker")

# ─── Pydantic Models ──────────────────────────────────────────────────────────

class TranscriptionSegment(BaseModel):
    text: str
    start: float
    end: float


class TranscriptionResponse(BaseModel):
    text: str
    language: str
    duration: float
    processing_time: float
    rtf: float
    segments: list[TranscriptionSegment]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_key: str | None
    model_path: str | None
    load_time: float | None


class ModelInfoResponse(BaseModel):
    key: str
    repo_id: str
    cached: bool
    path: str


# ─── FastAPI App with Lifespan ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, store in app.state."""
    # FastAPI lifespan expects to yield, synchronously set up model here
    # We load it synchronously in the lifespan context
    model_key = app.state.model_key if hasattr(app.state, "model_key") else "qwen3-asr-0.6b"
    if model_key:
        await load_model_sync(model_key)
    yield
    # Shutdown: unload
    app.state.engine = None
    app.state.model_key = None
    app.state.model_path = None
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def create_app(model_key: str = "qwen3-asr-0.6b", preload: bool = True) -> FastAPI:
    app = FastAPI(
        title="VoiceMLX STT API",
        description="Local offline speech-to-text API powered by mlx-audio on Apple Silicon",
        version="0.1.0",
    )
    app.state.model_key = model_key
    app.state.model_path = None
    app.state.engine = None
    app.state.load_time = None
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── Helpers ───────────────────────────────────────────────────────────────

    def get_engine():
        if app.state.engine is None:
            raise HTTPException(503, "Model not loaded. POST /startup first.")
        return app.state.engine

    async def load_model_sync(key: str):
        from voicemlx.core.model_hub import ModelHub
        from voicemlx.core.asr_engine import ASREngine

        hub = ModelHub()
        if key not in ["qwen3-asr-0.6b", "qwen3-asr-1.7b"]:
            raise ValueError(f"Unknown model: {key}")

        model_path = hub.get_model_path(key)
        if not hub.is_available(key):
            print(f"Downloading {key}...")
            hub.download(key, progress_callback=lambda m: print(f"  {m}"))

        engine = ASREngine()
        t0 = time.time()
        engine.load(key, model_path)
        app.state.engine = engine
        app.state.model_key = key
        app.state.model_path = model_path
        app.state.load_time = time.time() - t0
        print(f"Model loaded in {app.state.load_time:.1f}s")

    def sync_transcribe(tmp_path: Path, language: str, output_format: str) -> dict:
        return get_engine().transcribe(tmp_path, language=language, output_format=output_format)

    # ─── Routes ────────────────────────────────────────────────────────────────

    @app.post("/startup", response_model=HealthResponse)
    async def startup(model_key: str = "qwen3-asr-0.6b"):
        """Load or reload the ASR model."""
        if app.state.engine is not None and app.state.model_key == model_key:
            return HealthResponse(
                status="already_loaded",
                model_loaded=True,
                model_key=app.state.model_key,
                model_path=str(app.state.model_path),
                load_time=app.state.load_time,
            )
        await load_model_sync(model_key)
        return HealthResponse(
            status="loaded",
            model_loaded=True,
            model_key=app.state.model_key,
            model_path=str(app.state.model_path),
            load_time=app.state.load_time,
        )

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(
            status="ready" if app.state.engine else "no_model",
            model_loaded=app.state.engine is not None,
            model_key=app.state.model_key,
            model_path=str(app.state.model_path) if app.state.model_path else None,
            load_time=app.state.load_time,
        )

    @app.post("/transcribe", response_model=TranscriptionResponse)
    async def transcribe(
        file: UploadFile = File(...),
        language: str = Form("auto"),
        output_format: Literal["txt", "srt", "vtt", "json"] = Form("txt"),
    ):
        MAX_BYTES = 50 * 1024 * 1024  # 50 MB

        content = await file.read()
        if len(content) > MAX_BYTES:
            raise HTTPException(413, f"File too large: {len(content)} bytes (max 50MB)")

        suffix = Path(file.filename).suffix.lower() if file.filename else ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            info = sf.info(str(tmp_path))
            duration = info.frames / info.samplerate
            if duration > 30 * 60:
                raise HTTPException(413, f"Audio too long: {duration:.0f}s (max 30 min)")

            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                _executor,
                partial(sync_transcribe, tmp_path, language, output_format),
            )

            segments = []
            if result.get("segments"):
                for seg in result["segments"]:
                    segments.append(TranscriptionSegment(
                        text=seg.get("text", ""),
                        start=seg.get("start", 0.0),
                        end=seg.get("end", 0.0),
                    ))

            return TranscriptionResponse(
                text=result.get("text", ""),
                language=result.get("language", language),
                duration=result.get("duration", 0.0),
                processing_time=result.get("processing_time", 0.0),
                rtf=result.get("rtf", 0.0),
                segments=segments,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/transcribe/url", response_model=TranscriptionResponse)
    async def transcribe_url(
        url: str = Form(...),
        language: str = Form("auto"),
        output_format: Literal["txt", "srt", "vtt", "json"] = Form("txt"),
    ):
        import httpx

        try:
            with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
                with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                    r = client.get(url)
                    r.raise_for_status()
                    tmp.write(r.content)
                tmp_path = Path(tmp.name)
        except httpx.HTTPError as e:
            raise HTTPException(400, f"Failed to download audio: {e}")

        try:
            info = sf.info(str(tmp_path))
            duration = info.frames / info.samplerate
            if duration > 30 * 60:
                raise HTTPException(413, f"Audio too long: {duration:.0f}s (max 30 min)")

            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                _executor,
                partial(sync_transcribe, tmp_path, language, output_format),
            )

            segments = []
            if result.get("segments"):
                for seg in result["segments"]:
                    segments.append(TranscriptionSegment(
                        text=seg.get("text", ""),
                        start=seg.get("start", 0.0),
                        end=seg.get("end", 0.0),
                    ))

            return TranscriptionResponse(
                text=result.get("text", ""),
                language=result.get("language", language),
                duration=result.get("duration", 0.0),
                processing_time=result.get("processing_time", 0.0),
                rtf=result.get("rtf", 0.0),
                segments=segments,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/models", response_model=list[ModelInfoResponse])
    def list_models():
        from voicemlx.core.model_hub import ModelHub, MODEL_CONFIGS
        hub = ModelHub()
        return [
            ModelInfoResponse(
                key=key,
                repo_id=cfg["repo"],
                cached=hub.is_available(key),
                path=str(hub.get_model_path(key)),
            )
            for key, cfg in MODEL_CONFIGS.items()
        ]

    @app.post("/unload")
    def unload():
        app.state.engine = None
        app.state.model_key = None
        app.state.model_path = None
        app.state.load_time = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        return {"status": "unloaded"}

    return app


app = create_app()


# ─── Exception Handlers ───────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    print(f"[ERROR] {request.method} {request.url}: {exc}")
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "type": type(exc).__name__},
    )


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="VoiceMLX STT Server")
    parser.add_argument("--model", default="qwen3-asr-0.6b")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--preload", default=True, type=bool)
    args = parser.parse_args()

    application = create_app(model_key=args.model, preload=args.preload)

    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
