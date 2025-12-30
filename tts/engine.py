import os
import sys
import re
import torch
import numpy as np
import soundfile as sf
import sounddevice as sd
from TTS.api import TTS
from scipy import signal
from langdetect import detect, LangDetectException
import gc
import warnings
warnings.filterwarnings('ignore')

class TTSEngine:
    def __init__(self, gpu=True, model_name=None):
        """
        Initialize TTS Engine with automatic GPU detection
        Args:
            gpu: Use GPU if available (default: True)
            model_name: Name of TTS model
        """
        print("=" * 60)
        print("INITIALIZING TTS ENGINE")
        print("=" * 60)
        self._print_system_info()
        self.gpu_available = False
        self.gpu_name = "None"
        self.gpu_memory = 0
        if gpu:
            self._detect_gpu()
        if self.gpu_available and gpu:
            self.device = "cuda"
            self.low_vram_mode = True
            print(f"✅ Using GPU: {self.gpu_name} ({self.gpu_memory:.1f}GB)")
            print("⚠️ Low VRAM mode enabled for GTX 1650")
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'
            torch.cuda.empty_cache()
            gc.collect()
        else:
            self.device = "cpu"
            self.low_vram_mode = False
            print("⚠️ Using CPU mode")
        if model_name:
            self.model_name = model_name
        else:
            self.model_name = "tts_models/multilingual/multi-dataset/xtts_v2"
        self.tts = None
        self.load_model()
    
    def _print_system_info(self):
        """Print system information"""
        import platform
        import psutil
        print(f"Python: {sys.version}")
        print(f"System: {platform.system()} {platform.release()}")
        print(f"Processor: {platform.processor()}")
        ram = psutil.virtual_memory()
        print(f"RAM: {ram.total / (1024**3):.1f}GB ({ram.percent}% used)")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA Version: {torch.version.cuda}")
    
    def _detect_gpu(self):
        """Detect GPU with detailed information"""
        try:
            if torch.cuda.is_available():
                self.gpu_available = True
                self.gpu_name = torch.cuda.get_device_name(0)
                self.gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"\n🎮 GPU DETECTED:")
                print(f"  Name: {self.gpu_name}")
                print(f"  VRAM: {self.gpu_memory:.1f}GB")
                print(f"  Compute Capability: {torch.cuda.get_device_capability(0)}")
                print(f"  CUDA Cores: ~{self._estimate_cuda_cores()}")
                print("  Testing GPU...")
                test_tensor = torch.ones(1).cuda()
                result = test_tensor * 2
                print(f"  GPU Test: ✓ Working")
                del test_tensor, result
                torch.cuda.empty_cache() 
            else:
                print("\n❌ No GPU detected. Check:")
                print("  1. NVIDIA drivers installed?")
                print("  2. CUDA toolkit installed?")
                print("  3. PyTorch installed with CUDA support?")
        except Exception as e:
            print(f"\n⚠️ GPU detection error: {e}")
    
    def _estimate_cuda_cores(self):
        """Estimate CUDA cores based on GPU model"""
        gpu_lower = self.gpu_name.lower()
        gpu_cores = {
            'gtx 1650': 896,
            'gtx 1660': 1408,
            'rtx 2060': 1920,
            'rtx 2070': 2304,
            'rtx 2080': 2944,
            'rtx 3060': 3584,
            'rtx 3070': 5888,
            'rtx 3080': 8704,
            'rtx 3090': 10496,
            'rtx 4090': 16384,
        }
        for gpu, cores in gpu_cores.items():
            if gpu in gpu_lower:
                return cores
        return "Unknown"
    
    def clean_text(self, text):
        """Clean text for TTS processing"""
        if not text or not isinstance(text, str):
            return ""
        quote_replacements = {
            '""': '"', '"': '"', '"': '"', '"': '"',
            "'": "'", "'": "'", "'": "'", "'": "'",
            '«': '"', '»': '"', '‹': "'", '›': "'",
        }
        for curly, straight in quote_replacements.items():
            text = text.replace(curly, straight)
        replacements = {
            '&': ' and ', '@': ' at ', '#': ' hash ', '$': ' dollar ',
            '%': ' percent ', '+': ' plus ', '=': ' equals ',
            '<': ' less than ', '>': ' greater than ',
            '|': ' ', '\\': ' ', '/': ' ', '~': ' ', '^': ' ', '*': ' ',
            '_': ' ', '[': ' ', ']': ' ', '{': ' ', '}': ' ', '`': ' ',
            '©': ' copyright ', '®': ' registered ', '™': ' trademark ',
            '°': ' degrees ', '€': ' euro ', '£': ' pound ',
            '¥': ' yen ', '₹': ' rupee ', '¢': ' cent ',
            '—': ' ', '–': ' ', '…': '...', '•': ' ', '·': ' ',
            '§': ' section ', '¶': ' paragraph ', '†': ' ', '‡': ' ',
            '±': ' plus or minus ', 'µ': ' micro ', '×': ' times ',
            '÷': ' divided by ',
        }
        cleaned = text
        for symbol, replacement in replacements.items():
            cleaned = cleaned.replace(symbol, replacement)
        cleaned = re.sub(r'[^\w\s.,!?;:\'"()\-\u0400-\u04FF\u0600-\u06FF\u3040-\u309F\u30A0-\u30FF\uAC00-\uD7AF\u4E00-\u9FFF\u0900-\u097F]', ' ', cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned)
        cleaned = re.sub(r'\s+([.,!?;:])', r'\1', cleaned)
        cleaned = re.sub(r'([.,!?;:])\s+', r'\1 ', cleaned)
        return cleaned.strip()
    
    def load_model(self):
        """Load TTS model with optimizations"""
        try:
            print(f"\n📦 Loading model: {self.model_name}")
            print(f"   Device: {self.device.upper()}")
            if self.device == "cuda":
                torch.cuda.empty_cache()
                gc.collect()
            self.tts = TTS(
                model_name=self.model_name,
                progress_bar=True,
                gpu=(self.device == "cuda")
            )
            if self.device == "cuda":
                self.tts = self.tts.to(self.device)
            print(f"✅ Model loaded successfully!")
            print(f"   Voice Cloning: {self.supports_voice_cloning()}")
            print(f"   Multilingual: {self.is_multilingual_model()}")
            if self.device == "cuda":
                torch.cuda.empty_cache()
                gc.collect()
                
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            fallback_models = [
                "tts_models/multilingual/multi-dataset/your_tts",
                "tts_models/en/ljspeech/tacotron2-DDC",
            ]
            for fallback in fallback_models:
                try:
                    print(f"   Trying fallback: {fallback}")
                    self.tts = TTS(
                        model_name=fallback,
                        progress_bar=True,
                        gpu=(self.device == "cuda")
                    )
                    if self.device == "cuda":
                        self.tts = self.tts.to(self.device)
                    self.model_name = fallback
                    print(f"✅ Fallback model loaded: {fallback}")
                    return
                except Exception as e2:
                    print(f"   Fallback failed: {e2}")
            raise Exception(f"Could not load any TTS model. Error: {e}")
    
    def detect_language(self, text):
        """Detect language from text"""
        try:
            if not text or len(text.strip()) < 3:
                return 'en'
            clean_text = re.sub(r'[^\w\s]', ' ', text[:500])
            lang_code = detect(clean_text)
            xtts_languages = {
                'en': 'en', 'es': 'es', 'fr': 'fr', 'de': 'de', 'it': 'it',
                'pt': 'pt', 'pl': 'pl', 'tr': 'tr', 'ru': 'ru', 'nl': 'nl',
                'cs': 'cs', 'ar': 'ar', 'zh-cn': 'zh-cn', 'zh': 'zh-cn',
                'ja': 'ja', 'hu': 'hu', 'ko': 'ko', 'hi': 'hi',
            }
            return xtts_languages.get(lang_code, 'en') 
        except Exception:
            return 'en'
    
    def is_multilingual_model(self):
        """Check if model is multilingual"""
        model_lower = self.model_name.lower()
        return any(keyword in model_lower 
                  for keyword in ['multilingual', 'xtts', 'your_tts', 'multi-dataset'])
    
    def supports_voice_cloning(self):
        """Check if model supports voice cloning"""
        model_lower = self.model_name.lower()
        return any(keyword in model_lower 
                  for keyword in ['xtts', 'your_tts'])
    
    def optimize_text_for_vram(self, text, max_chars=300):
        """Split text for low VRAM systems"""
        if len(text) <= max_chars or not self.low_vram_mode:
            return [text]
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= max_chars:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks
    
    def speak(self, text, speaker_wav=None, language=None, volume=1.0, 
              pitch=1.0, use_female_voice=False, output_device=None):
        """
        Generate speech with voice cloning
        """
        if self.tts is None:
            raise Exception("TTS model not loaded")
        try:
            print("\n" + "=" * 60)
            print("🎙️ STARTING VOICE CLONING")
            print("=" * 60)
            if self.device == "cuda":
                torch.cuda.empty_cache()
                gc.collect()
            original_text = text
            text = self.clean_text(text)
            if not text.strip():
                raise Exception("Text is empty after cleaning")
            print(f"📝 Text: {len(text)} characters")
            print(f"🔧 Device: {self.device.upper()}")
            if language is None:
                language = self.detect_language(text)
            print(f"🌍 Language: {language}")
            if self.supports_voice_cloning():
                if not speaker_wav or not os.path.exists(speaker_wav):
                    raise Exception("Voice sample required for cloning")
                try:
                    audio, sr = sf.read(speaker_wav)
                    duration = len(audio) / sr
                    print(f"🎤 Voice Sample: {duration:.1f}s at {sr}Hz")
                    if duration < 2:
                        print("⚠️ Warning: Voice sample is short (<2s)")
                    elif duration > 20:
                        print("⚠️ Trimming voice sample to 20s")
                        audio = audio[:int(20 * sr)]
                        sf.write(speaker_wav, audio, sr)
                except Exception as e:
                    raise Exception(f"Invalid voice sample: {e}")
            text_chunks = self.optimize_text_for_vram(text)
            if len(text_chunks) > 1:
                print(f"⚠️ Splitting text into {len(text_chunks)} chunks for low VRAM")
            output_files = []
            for i, chunk in enumerate(text_chunks):
                print(f"\n🔄 Processing chunk {i+1}/{len(text_chunks)}...")
                output_path = f"output/generated_{i}.wav" if len(text_chunks) > 1 else "output/generated.wav"
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                if self.supports_voice_cloning() and speaker_wav:
                    self.tts.tts_to_file(
                        text=chunk,
                        speaker_wav=speaker_wav,
                        language=language,
                        file_path=output_path
                    )
                elif self.is_multilingual_model():
                    self.tts.tts_to_file(
                        text=chunk,
                        language=language,
                        file_path=output_path
                    )
                else:
                    self.tts.tts_to_file(
                        text=chunk,
                        file_path=output_path
                    )
                audio_data, sample_rate = sf.read(output_path)
                if pitch != 1.0 and 0.5 <= pitch <= 2.0:
                    print(f"   Adjusting pitch: {pitch:.2f}x")
                    if len(audio_data.shape) > 1:
                        new_length = int(audio_data.shape[0] / pitch)
                        audio_data = signal.resample(audio_data, new_length, axis=0, window='hann')
                    else:
                        new_length = int(len(audio_data) / pitch)
                        audio_data = signal.resample(audio_data, new_length, window='hann')
                if volume != 1.0 and 0.1 <= volume <= 3.0:
                    print(f"   Adjusting volume: {volume:.2f}x")
                    audio_data = audio_data * volume
                    max_val = np.abs(audio_data).max()
                    if max_val > 0:
                        audio_data = audio_data / max_val * 0.95
                sf.write(output_path, audio_data, sample_rate)
                output_files.append(output_path)
                print(f"✅ Chunk saved: {output_path}")
                if self.low_vram_mode and i < len(text_chunks) - 1:
                    torch.cuda.empty_cache()
                    gc.collect()
            if len(output_files) > 1:
                print("\n🔗 Combining chunks...")
                combined = []
                for file in output_files:
                    audio, sr = sf.read(file)
                    combined.append(audio)
                combined_audio = np.concatenate(combined)
                final_output = "output/generated.wav"
                sf.write(final_output, combined_audio, sr)
                for file in output_files:
                    if file != final_output:
                        os.remove(file)
            else:
                final_output = output_files[0]
            print(f"\n✅ VOICE CLONING COMPLETE")
            print(f"📁 Output: {final_output}")
            print("=" * 60)
            if output_device:
                self.play_audio(final_output, output_device)
            
            return final_output
            
        except Exception as e:
            print(f"\n❌ Voice cloning failed: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def play_audio(self, audio_file, device_name=None):
        """Play audio file"""
        try:
            if not os.path.exists(audio_file):
                raise Exception(f"Audio file not found: {audio_file}")
            audio_data, sample_rate = sf.read(audio_file)
            duration = len(audio_data) / sample_rate
            print(f"\n🔊 Playing audio ({duration:.1f}s)...")
            device_index = None
            if device_name:
                devices = sd.query_devices()
                for i, d in enumerate(devices):
                    if d['name'] == device_name and d['max_output_channels'] > 0:
                        device_index = i
                        break
            if device_index is None and device_name:
                print(f"⚠️ Device '{device_name}' not found, using default")
            sd.play(audio_data, sample_rate, device=device_index)
            sd.wait()
            print("✅ Playback complete")
        except Exception as e:
            print(f"❌ Error playing audio: {e}")
    
    def get_available_models(self):
        """Get list of available models"""
        try:
            models = TTS().list_models()
            return models[:10] 
        except:
            return []