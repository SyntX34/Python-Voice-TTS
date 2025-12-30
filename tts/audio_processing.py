import librosa
import soundfile as sf
def change_pitch(input_wav, output_wav, steps):
    y, sr = librosa.load(input_wav)
    y = librosa.effects.pitch_shift(y, sr, steps)
    sf.write(output_wav, y, sr)
def change_volume(input_wav, output_wav, volume):
    y, sr = librosa.load(input_wav)
    sf.write(output_wav, y * volume, sr)
