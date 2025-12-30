import os

SAMPLE_RATE = 22050
OUTPUT_PATH = "output/generated.wav"
VOICE_SAMPLES_DIR = "voices"
DEFAULT_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
FALLBACK_MODEL = "tts_models/multilingual/multi-dataset/your_tts"
CPU_MODEL = "tts_models/en/ljspeech/tacotron2-DDC"
MIN_VOICE_DURATION = 2.0 
OPTIMAL_VOICE_DURATION = 10.0
MAX_VOICE_DURATION = 30.0
MAX_TEXT_LENGTH_LOW_VRAM = 250
MAX_TEXT_LENGTH_HIGH_VRAM = 1000
os.makedirs("output", exist_ok=True)
os.makedirs(VOICE_SAMPLES_DIR, exist_ok=True)
os.makedirs("temp", exist_ok=True)