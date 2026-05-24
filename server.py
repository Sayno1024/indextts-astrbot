"""IndexTTS2 OpenAI-compatible TTS server for AstrBot.
Startup: loads IndexTTSv2 (8-bit) + precomputed speaker .npz.
Endpoint: POST /v1/audio/speech — OpenAI/AstrBot compatible."""
import io
import os
import re
import time
import logging
from contextlib import asynccontextmanager

import soundfile as sf
import numpy as np
import librosa
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel

os.environ.setdefault("HF_HUB_OFFLINE", "1")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("indextts-server")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models/mlx-indexTTS-2.0")
SPEAKER_NPZ = os.path.join(MODEL_DIR, "luoxina_speaker.npz")
tts = None

# Emotion keyword detection
EMOTION_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"难过|伤心|悲伤|低落|哭泣|悲哀|难过|痛哭|泪|忧伤|沮丧"), "sad"),
    (re.compile(r"哈哈|开心|高兴|太好了|太好啦|太棒了|快乐|幸福|愉快|兴奋|激动|好耶|耶"), "happy"),
    (re.compile(r"生气|愤怒|可恶|混蛋|该死|讨厌|气死|怒火|烦死|恼火"), "angry"),
    (re.compile(r"不会吧|居然|天啊|天哪|不是吧|哇塞|竟然|怎么可能|啊[？?！!]"), "surprised"),
    (re.compile(r"害怕|恐惧|可怕|恐怖|好怕|吓死|惊悚|毛骨悚然"), "afraid"),
    (re.compile(r"唉|好吧|算了|无奈|无聊|没意思|郁闷|烦躁"), "melancholic"),
]


def detect_emotion(text: str) -> str:
    """Detect emotion from Chinese text keywords. Returns emotion name or 'calm'."""
    for pattern, emotion in EMOTION_RULES:
        if pattern.search(text):
            return emotion
    return "calm"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tts
    from mlx_indextts.generate_v2 import IndexTTSv2

    logger.info("Loading IndexTTSv2 (8-bit) with precomputed speaker...")
    t0 = time.time()
    tts = IndexTTSv2(model_dir=MODEL_DIR, memory_limit_gb=12.0, quantize_bits=8)
    elapsed = time.time() - t0
    logger.info(f"Model loaded in {elapsed:.1f}s, speaker: {SPEAKER_NPZ}")
    yield
    logger.info("Shutting down")


app = FastAPI(title="IndexTTS2 Server", lifespan=lifespan)


class SpeechRequest(BaseModel):
    model: str = "indextts2"
    input: str
    voice: str = "luoxina"
    response_format: str = "wav"


@app.get("/health")
async def health():
    return {"status": "ok", "model": "IndexTTSv2", "speaker": "luoxina"}


@app.post("/v1/audio/speech")
@app.post("/audio/speech")
async def audio_speech(req: SpeechRequest):
    if not req.input.strip():
        raise HTTPException(400, "input is empty")

    emotion = detect_emotion(req.input)
    logger.info(f"TTS request: {len(req.input)} chars, voice={req.voice}, emotion={emotion}")
    logger.info(f"  text: {req.input[:80]}...")

    try:
        t0 = time.time()
        audio = tts.generate(
            text=req.input,
            reference_audio=SPEAKER_NPZ,
            emotion=emotion,
            emo_alpha=0.8,
            temperature=0.8,
            diffusion_steps=25,
            cfg_rate=0.7,
            verbose=True,
        )
        gen_time = time.time() - t0
    except Exception as e:
        logger.error(f"TTS generation failed: {e}")
        raise HTTPException(500, f"TTS generation failed: {e}")

    # Resample 22050→24000 for QQ platform compatibility
    audio_24k = librosa.resample(audio, orig_sr=22050, target_sr=24000)
    buf = io.BytesIO()
    sf.write(buf, audio_24k, 24000, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()
    duration = len(audio_24k) / 24000

    logger.info(f"Generated {duration:.1f}s audio in {gen_time:.1f}s (RTF: {gen_time / duration:.1f})")

    # Return as streaming response — AstrBot reads 1024-byte chunks
    return Response(
        content=wav_bytes,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": "inline",
            "X-Emotion": emotion,
            "X-Generation-Time": f"{gen_time:.1f}s",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8210, log_level="info")