import os
import time
import threading
import torch
import numpy as np
import customtkinter as ctk
from tkinter import filedialog, messagebox
import sounddevice as sd
import soundfile as sf
from tts.engine import TTSEngine

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class MainWindow(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("🎙️ Voice Cloner TTS")
        self.geometry("1000x900")
        self.voice_path = None
        self.is_recording = False
        self.is_paused = False
        self.audio_data = []
        self.record_start_time = None
        self.engine = None
        self.gpu_available = torch.cuda.is_available()
        self.gpu_name = "None"
        self.gpu_memory = 0
        if self.gpu_available:
            try:
                self.gpu_name = torch.cuda.get_device_name(0)
                self.gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"✅ GPU Detected: {self.gpu_name} ({self.gpu_memory:.1f}GB)")
            except:
                print("⚠️ GPU detection failed")
        self.create_widgets()
        self.load_default_engine()
    
    def create_widgets(self):
        """Create UI widgets"""
        main_container = ctk.CTkFrame(self)
        main_container.pack(fill="both", expand=True, padx=10, pady=10)
        title_frame = ctk.CTkFrame(main_container)
        title_frame.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(
            title_frame,
            text="🎙️ VOICE CLONING TTS",
            font=("Arial", 24, "bold")
        ).pack(pady=5)
        gpu_text = f"🎮 GPU: {self.gpu_name}"
        if self.gpu_available:
            gpu_text += f" ({self.gpu_memory:.1f}GB VRAM) - ✅ READY"
        else:
            gpu_text += " - ⚠️ CPU MODE"
        self.gpu_status_label = ctk.CTkLabel(
            title_frame,
            text=gpu_text,
            font=("Arial", 12),
            text_color="lightgreen" if self.gpu_available else "orange"
        )
        self.gpu_status_label.pack(pady=5)
        model_frame = ctk.CTkFrame(main_container)
        model_frame.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(
            model_frame,
            text="Model:",
            font=("Arial", 14, "bold")
        ).pack(side="left", padx=10)
        self.model_var = ctk.StringVar(value="tts_models/multilingual/multi-dataset/xtts_v2")
        self.model_menu = ctk.CTkOptionMenu(
            model_frame,
            values=[
                "tts_models/multilingual/multi-dataset/xtts_v2",
                "tts_models/multilingual/multi-dataset/your_tts",
                "tts_models/en/ljspeech/tacotron2-DDC"
            ],
            variable=self.model_var,
            width=400,
            font=("Arial", 12)
        )
        self.model_menu.pack(side="left", padx=5)
        self.load_btn = ctk.CTkButton(
            model_frame,
            text="Load Model",
            command=self.load_engine,
            width=120,
            font=("Arial", 12, "bold")
        )
        self.load_btn.pack(side="left", padx=5)
        self.status_label = ctk.CTkLabel(
            main_container,
            text="✅ Ready to clone your voice!",
            font=("Arial", 13),
            text_color="lightgreen"
        )
        self.status_label.pack(pady=5)
        voice_frame = ctk.CTkFrame(main_container)
        voice_frame.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(
            voice_frame,
            text="🎤 YOUR VOICE SAMPLE",
            font=("Arial", 16, "bold")
        ).pack(anchor="w", padx=15, pady=10)
        self.voice_info = ctk.CTkLabel(
            voice_frame,
            text="❌ No voice sample loaded. Record or upload your voice.",
            font=("Arial", 12),
            text_color="orange"
        )
        self.voice_info.pack(anchor="w", padx=15, pady=5)
        control_frame = ctk.CTkFrame(voice_frame)
        control_frame.pack(fill="x", padx=15, pady=10)
        self.record_btn = ctk.CTkButton(
            control_frame,
            text="🎙️ Start Recording",
            command=self.toggle_recording,
            width=180,
            height=40,
            font=("Arial", 13, "bold"),
            fg_color="#2ecc71",
            hover_color="#27ae60"
        )
        self.record_btn.pack(side="left", padx=5)
        self.upload_btn = ctk.CTkButton(
            control_frame,
            text="📂 Upload Voice",
            command=self.upload_voice,
            width=180,
            height=40,
            font=("Arial", 13, "bold")
        )
        self.upload_btn.pack(side="left", padx=5)
        stats_frame = ctk.CTkFrame(voice_frame)
        stats_frame.pack(fill="x", padx=15, pady=10)
        self.duration_label = ctk.CTkLabel(
            stats_frame,
            text="Duration: 0.0s",
            font=("Arial", 12)
        )
        self.duration_label.pack(side="left", padx=20)
        self.level_label = ctk.CTkLabel(
            stats_frame,
            text="Level: 0.0",
            font=("Arial", 12)
        )
        self.level_label.pack(side="left", padx=20)
        text_frame = ctk.CTkFrame(main_container)
        text_frame.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(
            text_frame,
            text="📝 Text to Speak:",
            font=("Arial", 16, "bold")
        ).pack(anchor="w", padx=15, pady=10)
        self.text_input = ctk.CTkTextbox(
            text_frame,
            height=120,
            width=950,
            font=("Arial", 12)
        )
        self.text_input.pack(padx=15, pady=10)
        self.text_input.insert("1.0", "Hello! This is my cloned voice speaking.")
        settings_frame = ctk.CTkFrame(main_container)
        settings_frame.pack(fill="x", padx=10, pady=10)
        pitch_frame = ctk.CTkFrame(settings_frame)
        pitch_frame.pack(side="left", padx=20, pady=10)
        ctk.CTkLabel(
            pitch_frame,
            text="Pitch",
            font=("Arial", 13, "bold")
        ).pack()
        self.pitch_slider = ctk.CTkSlider(
            pitch_frame,
            from_=0.5,
            to=2.0,
            number_of_steps=30,
            width=200,
            command=self.update_pitch_label
        )
        self.pitch_slider.set(1.0)
        self.pitch_slider.pack(pady=5)
        self.pitch_label = ctk.CTkLabel(
            pitch_frame,
            text="1.00",
            font=("Arial", 12)
        )
        self.pitch_label.pack()
        vol_frame = ctk.CTkFrame(settings_frame)
        vol_frame.pack(side="left", padx=20, pady=10)
        ctk.CTkLabel(
            vol_frame,
            text="Volume",
            font=("Arial", 13, "bold")
        ).pack()
        self.volume_slider = ctk.CTkSlider(
            vol_frame,
            from_=0.1,
            to=3.0,
            number_of_steps=30,
            width=200,
            command=self.update_volume_label
        )
        self.volume_slider.set(1.0)
        self.volume_slider.pack(pady=5)
        
        self.volume_label = ctk.CTkLabel(
            vol_frame,
            text="1.00",
            font=("Arial", 12)
        )
        self.volume_label.pack()
        gender_frame = ctk.CTkFrame(settings_frame)
        gender_frame.pack(side="left", padx=20, pady=10)
        ctk.CTkLabel(
            gender_frame,
            text="Voice Type",
            font=("Arial", 13, "bold")
        ).pack()
        self.female_var = ctk.BooleanVar(value=False)
        self.female_switch = ctk.CTkSwitch(
            gender_frame,
            text="Female Voice",
            variable=self.female_var,
            font=("Arial", 12)
        )
        self.female_switch.pack(pady=10)
        device_frame = ctk.CTkFrame(main_container)
        device_frame.pack(fill="x", padx=10, pady=10)
        input_frame = ctk.CTkFrame(device_frame)
        input_frame.pack(side="left", padx=20, pady=10, fill="x", expand=True)
        ctk.CTkLabel(
            input_frame,
            text="🎤 Microphone",
            font=("Arial", 13, "bold")
        ).pack()
        self.input_devices = self.get_input_devices()
        self.input_var = ctk.StringVar(
            value=self.input_devices[0] if self.input_devices else "Default"
        )
        self.input_menu = ctk.CTkOptionMenu(
            input_frame,
            values=self.input_devices,
            variable=self.input_var,
            width=250,
            font=("Arial", 11)
        )
        self.input_menu.pack(pady=5)
        output_frame = ctk.CTkFrame(device_frame)
        output_frame.pack(side="left", padx=20, pady=10, fill="x", expand=True)
        ctk.CTkLabel(
            output_frame,
            text="🔊 Speakers",
            font=("Arial", 13, "bold")
        ).pack()
        self.output_devices = self.get_output_devices()
        self.output_var = ctk.StringVar(
            value=self.output_devices[0] if self.output_devices else "Default"
        )
        self.output_menu = ctk.CTkOptionMenu(
            output_frame,
            values=self.output_devices,
            variable=self.output_var,
            width=250,
            font=("Arial", 11)
        )
        self.output_menu.pack(pady=5)
        self.generate_btn = ctk.CTkButton(
            main_container,
            text="🚀 GENERATE CLONED VOICE",
            command=self.generate_speech,
            height=60,
            font=("Arial", 18, "bold"),
            fg_color="#9b59b6",
            hover_color="#8e44ad"
        )
        self.generate_btn.pack(fill="x", padx=10, pady=20)
    
    def get_input_devices(self):
        """Get available input devices"""
        try:
            devices = []
            for d in sd.query_devices():
                if d['max_input_channels'] > 0:
                    devices.append(d['name'])
            return devices
        except:
            return ["Default Microphone"]
    
    def get_output_devices(self):
        """Get available output devices"""
        try:
            devices = []
            for d in sd.query_devices():
                if d['max_output_channels'] > 0:
                    devices.append(d['name'])
            return devices
        except:
            return ["Default Speakers"]
    
    def update_pitch_label(self, value):
        self.pitch_label.configure(text=f"{float(value):.2f}")
    
    def update_volume_label(self, value):
        self.volume_label.configure(text=f"{float(value):.2f}")
    
    def load_default_engine(self):
        """Load default TTS engine"""
        self.status_label.configure(
            text="⏳ Loading voice cloning engine...",
            text_color="yellow"
        )
        def load():
            try:
                self.engine = TTSEngine(
                    gpu=True,
                    model_name=self.model_var.get()
                )
                self.status_label.configure(
                    text=f"✅ Engine ready! Using: {os.path.basename(self.model_var.get())}",
                    text_color="lightgreen"
                )
            except Exception as e:
                self.status_label.configure(
                    text=f"❌ Failed to load engine: {str(e)[:50]}...",
                    text_color="red"
                )
                messagebox.showerror("Error", f"Failed to load TTS engine:\n{str(e)[:200]}")
        threading.Thread(target=load, daemon=True).start()
    
    def load_engine(self):
        """Load selected engine"""
        self.status_label.configure(
            text=f"⏳ Loading {self.model_var.get()}...",
            text_color="yellow"
        )
        def load():
            try:
                self.engine = TTSEngine(
                    gpu=True,
                    model_name=self.model_var.get()
                )
                self.status_label.configure(
                    text=f"✅ Engine loaded: {os.path.basename(self.model_var.get())}",
                    text_color="lightgreen"
                )
            except Exception as e:
                self.status_label.configure(
                    text=f"❌ Load failed: {str(e)[:50]}...",
                    text_color="red"
                )
        threading.Thread(target=load, daemon=True).start()
    
    def toggle_recording(self):
        """Start/pause/resume recording"""
        if not self.is_recording:
            self.start_recording()
        elif self.is_recording and not self.is_paused:
            self.pause_recording()
        else:
            self.resume_recording()
    
    def start_recording(self):
        """Start recording voice sample"""
        self.is_recording = True
        self.is_paused = False
        self.audio_data = []
        os.makedirs("voices", exist_ok=True)
        self.voice_path = "voices/my_voice.wav"
        
        self.record_start_time = time.time()
        self.record_btn.configure(
            text="⏸️ Pause Recording",
            fg_color="#e74c3c",
            hover_color="#c0392b"
        )
        self.voice_info.configure(
            text="🔴 Recording... Speak clearly for 5-10 seconds",
            text_color="red"
        )
        threading.Thread(target=self.record_audio, daemon=True).start()
    
    def record_audio(self):
        """Record audio in separate thread"""
        samplerate = 44100
        channels = 1
        input_index = None
        for i, d in enumerate(sd.query_devices()):
            if d['name'] == self.input_var.get():
                input_index = i
                break
        def callback(indata, frames, time_info, status):
            if self.is_recording and not self.is_paused:
                self.audio_data.append(indata.copy())
                elapsed = time.time() - self.record_start_time
                self.duration_label.configure(text=f"Duration: {elapsed:.1f}s")
                level = np.abs(indata).mean()
                self.level_label.configure(text=f"Level: {level:.3f}")
        try:
            with sd.InputStream(
                callback=callback,
                channels=channels,
                samplerate=samplerate,
                device=input_index
            ):
                while self.is_recording:
                    time.sleep(0.1)
                    if time.time() - self.record_start_time > 30:
                        self.stop_recording()
                        break
        except Exception as e:
            self.status_label.configure(
                text=f"❌ Recording error: {e}",
                text_color="red"
            )
    
    def stop_recording(self):
        """Stop recording and save"""
        if not self.is_recording:
            return
        self.is_recording = False
        if self.audio_data:
            audio_array = np.concatenate(self.audio_data)
            duration = len(audio_array) / 44100
            sf.write(self.voice_path, audio_array, 44100)
            self.voice_info.configure(
                text=f"✅ Voice sample saved ({duration:.1f}s)",
                text_color="green"
            )
            self.status_label.configure(
                text=f"✅ Voice sample ready! ({duration:.1f}s)",
                text_color="lightgreen"
            )
        else:
            self.voice_info.configure(
                text="❌ No audio recorded",
                text_color="red"
            )
        self.record_btn.configure(
            text="🎙️ Start Recording",
            fg_color="#2ecc71",
            hover_color="#27ae60"
        )
        self.duration_label.configure(text="Duration: 0.0s")
        self.level_label.configure(text="Level: 0.0")
    
    def upload_voice(self):
        """Upload voice sample file"""
        path = filedialog.askopenfilename(
            title="Select Voice Sample",
            filetypes=[
                ("Audio Files", "*.wav *.mp3 *.flac *.m4a *.ogg"),
                ("All Files", "*.*")
            ]
        )
        if path:
            try:
                audio, sr = sf.read(path)
                duration = len(audio) / sr
                
                if duration < 2:
                    messagebox.showwarning(
                        "Short Sample",
                        f"Voice sample is short ({duration:.1f}s).\n"
                        "For best results, use 5-10 seconds of clear speech."
                    )
                self.voice_path = path
                self.voice_info.configure(
                    text=f"✅ Voice sample loaded ({duration:.1f}s)",
                    text_color="green"
                )
                self.status_label.configure(
                    text=f"✅ Voice sample ready! ({duration:.1f}s)",
                    text_color="lightgreen"
                )
            except Exception as e:
                messagebox.showerror("Error", f"Cannot load audio file:\n{str(e)[:100]}")
                self.voice_info.configure(
                    text="❌ Invalid audio file",
                    text_color="red"
                )
    
    def generate_speech(self):
        """Generate speech with cloned voice"""
        if not self.engine:
            messagebox.showwarning(
                "Engine Not Loaded",
                "Please load the TTS engine first!"
            )
            return
        if not self.voice_path or not os.path.exists(self.voice_path):
            messagebox.showwarning(
                "Voice Sample Required",
                "Please record or upload your voice sample first!\n"
                "Voice cloning requires a reference voice."
            )
            return
        text = self.text_input.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Text Required", "Please enter text to speak!")
            return
        pitch = self.pitch_slider.get()
        if self.female_var.get():
            pitch = min(pitch * 1.3, 2.0)
        self.status_label.configure(
            text="⏳ Cloning your voice... This may take a moment.",
            text_color="yellow"
        )
        self.generate_btn.configure(state="disabled")
        def generate():
            try:
                print("\n" + "="*60)
                print("STARTING VOICE CLONING")
                print("="*60)
                output_file = self.engine.speak(
                    text=text,
                    speaker_wav=self.voice_path,
                    language=None,
                    volume=self.volume_slider.get(),
                    pitch=pitch,
                    use_female_voice=self.female_var.get(),
                    output_device=self.output_var.get()
                )
                self.status_label.configure(
                    text=f"✅ Voice cloning complete!",
                    text_color="lightgreen"
                )
                self.engine.play_audio(output_file, self.output_var.get())
            except Exception as e:
                error_msg = str(e)
                print(f"\n❌ Voice cloning failed: {error_msg}")
                self.status_label.configure(
                    text=f"❌ Error: {error_msg[:50]}...",
                    text_color="red"
                )
                messagebox.showerror(
                    "Voice Cloning Failed",
                    f"Failed to generate speech:\n{error_msg[:200]}"
                )
            finally:
                self.generate_btn.configure(state="normal")
        threading.Thread(target=generate, daemon=True).start()
if __name__ == "__main__":
    app = MainWindow()
    app.mainloop()