"""Real-time transcription and translation web application."""

import asyncio
import json
import logging
import os
import struct
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from transcriber import WhisperTranscriber
from translator import OllamaTranslator

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Configuration
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "translategemma:12b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float16")

# Audio settings
SAMPLE_RATE = 16000

# Silence-based segmentation settings
MIN_BUFFER_SEC = 1.5          # Minimum audio before looking for silence
MAX_BUFFER_SEC = 10.0         # Force process if no silence found
SILENCE_WINDOW_SEC = 0.3      # Window size to check for silence
SILENCE_THRESHOLD = 0.015     # RMS threshold to consider as silence

MIN_BUFFER_SIZE = int(SAMPLE_RATE * MIN_BUFFER_SEC)
MAX_BUFFER_SIZE = int(SAMPLE_RATE * MAX_BUFFER_SEC)
SILENCE_WINDOW_SIZE = int(SAMPLE_RATE * SILENCE_WINDOW_SEC)

# Initialize app
app = FastAPI(title="Real-time Transcription & Translation")

# Initialize models (lazy loading)
transcriber: WhisperTranscriber | None = None
translator: OllamaTranslator | None = None


def get_transcriber() -> WhisperTranscriber:
    """Get or create the Whisper transcriber instance."""
    global transcriber
    if transcriber is None:
        transcriber = WhisperTranscriber(
            model_size=WHISPER_MODEL,
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
        )
    return transcriber


def get_translator() -> OllamaTranslator:
    """Get or create the Ollama translator instance."""
    global translator
    if translator is None:
        translator = OllamaTranslator(
            ollama_host=OLLAMA_HOST,
            model=OLLAMA_MODEL,
        )
    return translator


# Mount frontend static files
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


@app.get("/")
async def index():
    """Serve the main page."""
    index_file = frontend_path / "index.html"
    return FileResponse(str(index_file))


@app.get("/api/languages")
async def get_languages():
    """Get list of supported languages."""
    return WhisperTranscriber.get_supported_languages()


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    ollama_ok = get_translator().check_connection()
    return {
        "status": "ok",
        "whisper_model": WHISPER_MODEL,
        "ollama_model": OLLAMA_MODEL,
        "ollama_connected": ollama_ok,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time audio transcription and translation."""
    await websocket.accept()
    logger.info("WebSocket client connected")

    # Client settings (use a dict so background tasks see updates)
    state = {
        "source_lang": "ja",
        "target_lang": "en",
    }
    audio_buffer = np.array([], dtype=np.float32)
    is_processing = False  # Flag to prevent overlapping Whisper calls

    # Get model instances
    whisper = get_transcriber()
    trans = get_translator()

    async def process_and_send(audio_data: np.ndarray, src_lang: str, tgt_lang: str):
        """Background task: transcribe audio and translate, then send results."""
        nonlocal is_processing
        try:
            loop = asyncio.get_event_loop()

            # Transcribe
            transcribed_text = await loop.run_in_executor(
                None,
                whisper.transcribe,
                audio_data,
                src_lang,
            )

            if transcribed_text:
                # Send transcription result
                await websocket.send_json({
                    "type": "transcription",
                    "text": transcribed_text,
                    "lang": src_lang,
                })

                # Translate
                translated_text = await loop.run_in_executor(
                    None,
                    trans.translate,
                    transcribed_text,
                    src_lang,
                    tgt_lang,
                )

                if translated_text:
                    await websocket.send_json({
                        "type": "translation",
                        "text": translated_text,
                        "source_text": transcribed_text,
                        "source_lang": src_lang,
                        "target_lang": tgt_lang,
                    })
        except Exception as e:
            logger.error(f"Processing error: {e}")
        finally:
            is_processing = False

    try:
        while True:
            message = await websocket.receive()

            if "text" in message:
                # Control message (JSON)
                try:
                    data = json.loads(message["text"])
                    msg_type = data.get("type", "")

                    if msg_type == "config":
                        state["source_lang"] = data.get("source_lang", state["source_lang"])
                        state["target_lang"] = data.get("target_lang", state["target_lang"])
                        logger.info(f"Config updated: {state['source_lang']} -> {state['target_lang']}")
                        await websocket.send_json({
                            "type": "config_ack",
                            "source_lang": state["source_lang"],
                            "target_lang": state["target_lang"],
                        })

                    elif msg_type == "clear":
                        audio_buffer = np.array([], dtype=np.float32)
                        logger.info("Audio buffer cleared")

                except json.JSONDecodeError:
                    logger.warning("Invalid JSON received")

            elif "bytes" in message:
                # Audio data (Float32 PCM bytes)
                raw_bytes = message["bytes"]

                # Convert bytes to float32 numpy array
                num_samples = len(raw_bytes) // 4  # 4 bytes per float32
                if num_samples > 0:
                    audio_chunk = np.frombuffer(raw_bytes, dtype=np.float32)
                    audio_buffer = np.concatenate([audio_buffer, audio_chunk])

                    # Check if we should process (not already processing)
                    if not is_processing and len(audio_buffer) >= MIN_BUFFER_SIZE:
                        should_process = False

                        # Check for silence at the end of buffer (natural pause)
                        tail = audio_buffer[-SILENCE_WINDOW_SIZE:]
                        rms = np.sqrt(np.mean(tail ** 2))
                        if rms < SILENCE_THRESHOLD:
                            should_process = True
                            logger.debug(f"Silence detected (RMS={rms:.4f}), processing {len(audio_buffer)/SAMPLE_RATE:.1f}s")

                        # Force process if buffer is too large
                        elif len(audio_buffer) >= MAX_BUFFER_SIZE:
                            should_process = True
                            logger.debug(f"Max buffer reached, force processing {len(audio_buffer)/SAMPLE_RATE:.1f}s")

                        if should_process:
                            is_processing = True
                            process_audio = audio_buffer.copy()
                            audio_buffer = np.array([], dtype=np.float32)

                            # Launch as background task - does NOT block the receive loop
                            asyncio.create_task(
                                process_and_send(
                                    process_audio,
                                    state["source_lang"],
                                    state["target_lang"],
                                )
                            )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.close()
        except Exception:
            pass


@app.on_event("startup")
async def startup_event():
    """Pre-load models on startup."""
    logger.info("Starting application...")
    logger.info(f"Whisper model: {WHISPER_MODEL}")
    logger.info(f"Ollama model: {OLLAMA_MODEL}")
    logger.info(f"Ollama host: {OLLAMA_HOST}")

    # Pre-load whisper model
    try:
        get_transcriber()
        logger.info("Whisper model pre-loaded successfully")
    except Exception as e:
        logger.error(f"Failed to pre-load Whisper model: {e}")

    # Check Ollama connection
    try:
        trans = get_translator()
        if trans.check_connection():
            logger.info("Ollama connection verified")
        else:
            logger.warning("Ollama is not reachable yet - it may still be starting")
    except Exception as e:
        logger.warning(f"Ollama connection check failed: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
