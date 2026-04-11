"""VoiceMLX STT HTTP API Server

Usage:
    python -m voicemlx.server --asr-model qwen3-asr-0.6b --port 8080
    uvicorn voicemlx.server.main:app --host 0.0.0.0 --port 8080
"""
import argparse
import asyncio
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Literal

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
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
    asr_loaded: bool
    aligner_loaded: bool
    asr_model_key: str | None
    aligner_model_key: str | None


class ModelInfoResponse(BaseModel):
    key: str
    repo_id: str
    cached: bool
    path: str


# ─── FastAPI App ───────────────────────────────────────────────────────────────

def create_app(
    asr_model_key: str = "qwen3-asr-0.6b",
    aligner_model_key: str = "qwen3-aligner-0.6b",
) -> FastAPI:
    app = FastAPI(
        title="VoiceMLX STT API",
        description="Local offline speech-to-text API powered by mlx-audio on Apple Silicon",
        version="0.2.0",
    )

    # Model state
    app.state.asr_model_key = asr_model_key
    app.state.aligner_model_key = aligner_model_key
    app.state.asr_engine = None
    app.state.aligner_engine = None
    app.state.asr_load_time = None
    app.state.aligner_load_time = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── Helpers ───────────────────────────────────────────────────────────────

    def _get_hub():
        from voicemlx.core.model_hub import ModelHub
        return ModelHub()

    def _get_asr():
        if app.state.asr_engine is None:
            hub = _get_hub()
            key = app.state.asr_model_key
            if not hub.is_available(key):
                raise HTTPException(503, f"ASR model not cached. POST /download/{key} first.")
            path = hub.get_model_path(key)
            from voicemlx.core.asr_engine import ASREngine
            engine = ASREngine()
            t0 = time.time()
            engine.load(key, path)
            app.state.asr_engine = engine
            app.state.asr_load_time = time.time() - t0
        return app.state.asr_engine

    def _get_aligner():
        if app.state.aligner_engine is None:
            hub = _get_hub()
            key = app.state.aligner_model_key
            if not hub.is_available(key):
                raise HTTPException(503, f"Aligner model not cached. POST /download/{key} first.")
            path = hub.get_model_path(key)
            from voicemlx.core.aligner_engine import AlignerEngine
            engine = AlignerEngine()
            t0 = time.time()
            engine.load(path)
            app.state.aligner_engine = engine
            app.state.aligner_load_time = time.time() - t0
        return app.state.aligner_engine

    def _sync_transcribe(
        tmp_path: Path,
        language: str,
        output_format: str,
        alignment: bool,
    ) -> dict:
        asr = _get_asr()
        t0 = time.time()

        # Step 1: ASR
        result = asr.transcribe(tmp_path, language=language, output_format="json")

        # Step 2: Alignment (lazy load)
        aligner = None
        if alignment:
            aligner = _get_aligner()
            aligned = aligner.align(tmp_path, result["text"], language=language)
            # Replace ASR timestamps with aligned ones
            if aligned:
                for i, item in enumerate(aligned):
                    if i < len(result["segments"]):
                        result["segments"][i]["start"] = item.start_time
                        result["segments"][i]["end"] = item.end_time

        # Build output text from segments
        if output_format == "txt":
            result["text"] = "".join(seg["text"] for seg in result["segments"])
        elif output_format in ("srt", "vtt"):
            from voicemlx.core.asr_engine import _build_srt_from_segments
            result["text"] = _build_srt_from_segments(result["segments"])
            if output_format == "vtt":
                result["text"] = result["text"].replace(",", ".")

        elapsed = time.time() - t0
        duration = result.get("duration", 0.0)
        result["processing_time"] = elapsed
        result["rtf"] = elapsed / duration if duration > 0 else 0

        return result

    # ─── Routes ────────────────────────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(
            status="ready" if app.state.asr_engine else "asr_not_loaded",
            asr_loaded=app.state.asr_engine is not None,
            aligner_loaded=app.state.aligner_engine is not None,
            asr_model_key=app.state.asr_model_key,
            aligner_model_key=app.state.aligner_model_key,
        )

    @app.get("/models", response_model=list[ModelInfoResponse])
    def list_models():
        from voicemlx.core.model_hub import MODEL_CONFIGS, ALIGNER_CONFIGS, ModelHub
        hub = ModelHub()
        all_configs = {**MODEL_CONFIGS, **ALIGNER_CONFIGS}
        return [
            ModelInfoResponse(
                key=key,
                repo_id=cfg["repo"],
                cached=hub.is_available(key),
                path=str(hub.get_model_path(key)),
            )
            for key, cfg in all_configs.items()
        ]

    @app.post("/download/{model_key}")
    async def download_model(model_key: str):
        """Download a model to local cache."""
        hub = _get_hub()
        if not hub.is_available(model_key):
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                _executor,
                partial(hub.download, model_key),
            )
        return {
            "key": model_key,
            "cached": hub.is_available(model_key),
            "path": str(hub.get_model_path(model_key)),
        }

    @app.post("/transcribe", response_model=TranscriptionResponse)
    async def transcribe(
        file: UploadFile = File(...),
        language: str = Form("auto"),
        output_format: Literal["txt", "srt", "vtt", "json"] = Form("txt"),
        alignment: bool = Form(False),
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
                partial(_sync_transcribe, tmp_path, language, output_format, alignment),
            )

            segments = []
            for seg in result.get("segments", []):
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
        alignment: bool = Form(False),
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
                partial(_sync_transcribe, tmp_path, language, output_format, alignment),
            )

            segments = []
            for seg in result.get("segments", []):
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

    @app.post("/unload")
    def unload():
        """Unload all models and free memory."""
        if app.state.asr_engine:
            app.state.asr_engine.unload()
            app.state.asr_engine = None
        if app.state.aligner_engine:
            app.state.aligner_engine.unload()
            app.state.aligner_engine = None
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
    parser.add_argument("--asr-model", default="qwen3-asr-0.6b")
    parser.add_argument("--aligner-model", default="qwen3-aligner-0.6b")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    application = create_app(
        asr_model_key=args.asr_model,
        aligner_model_key=args.aligner_model,
    )

    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
