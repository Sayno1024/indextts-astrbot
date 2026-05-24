"""Pre-compute speaker conditioning from reference audio to .npz.
Saves ~6 seconds per generation by skipping W2V-BERT/CAMPPlus preprocessing."""
import os, time
from mlx_indextts.generate_v2 import IndexTTSv2

REF_AUDIO = os.path.expanduser("~/qwen3-tts/reference.wav")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models/mlx-indexTTS-2.0")
OUTPUT = os.path.join(MODEL_DIR, "luoxina_speaker.npz")

print(f"Reference: {REF_AUDIO}")
print(f"Model: {MODEL_DIR}")
print(f"Output: {OUTPUT}")

tts = IndexTTSv2(model_dir=MODEL_DIR, memory_limit_gb=12.0)
print("Computing speaker conditioning...")
t0 = time.time()
tts.save_speaker(REF_AUDIO, OUTPUT)
print(f"Done in {time.time() - t0:.1f}s → {OUTPUT}")