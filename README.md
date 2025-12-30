# 🎙️ Voice Cloner TTS - Professional Voice Cloning Tool

![Voice Cloning](https://img.shields.io/badge/Voice-Cloning-blue)
![Python](https://img.shields.io/badge/Python-3.10+-green)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU%2FCPU-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A **professional-grade voice cloning and text-to-speech application** built with Python using Coqui TTS XTTS v2. Clone your voice and generate natural-sounding speech in multiple languages.

---

## ✨ Features

### 🎯 Core Functionality
- **Voice Cloning**: Record or upload your voice and clone it instantly
- **Multi-language Support**: Auto-detects and supports 13+ languages
- **Real-time Generation**: Generate speech in your cloned voice in seconds
- **Quality Control**: Audio normalization, pitch, and volume adjustments

### 🎛️ Advanced Controls
- **Pitch Adjustment**: Fine-tune voice pitch (0.5x to 2.0x)
- **Volume Control**: Adjust output volume (0.1x to 3.0x)
- **Gender Modulation**: Toggle between natural/female voice characteristics
- **Device Selection**: Choose specific input/output audio devices

### 🖥️ Modern UI
- **Dark/Light Themes**: CustomTkinter-based modern interface
- **Real-time Monitoring**: Live audio level and duration display
- **Hardware Detection**: Automatic GPU/CPU detection and optimization
- **Model Selection**: Switch between different TTS engines

### 🔧 Technical Features
- **GPU Acceleration**: CUDA support for NVIDIA GPUs (GTX 1650+ optimized)
- **Low VRAM Mode**: Automatic optimization for 4GB VRAM systems
- **Batch Processing**: Handles long texts with automatic chunking
- **Audio Formats**: Supports WAV, MP3, FLAC, M4A

---

### Quickstart

### System Requirements Display
- **CPU**: Intel i5-3470 (4C/8T) | 3.2GHz
- **RAM**: 16.0GB | Used: 8.2GB (51.2%)
- **GPU**: NVIDIA GeForce GTX 1650 | 4.0GB VRAM | CUDA 13.1
- **OS**: Windows 10/11

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.10** (64-bit)
- **NVIDIA GPU** (GTX 1650 or better recommended)
- **NVIDIA Drivers** (latest)
- **CUDA Toolkit 12.1** (optional, for GPU acceleration)

### Installation
```bash
git clone https://github.com/SyntX34/Python-Voice-TTS.git
```
```bash
cd Python-Voice-TTS
```

# 2. Create virtual environment
```bash
python -m venv voice_tts
```
```bash
.\voice_tts\Scripts\activate
```

# 3. Install requirements
```bash
pip install -r requirements.txt
```

# 4. Run the application
```bash
python app.py
```