import sounddevice as sd
import soundfile as sf
import threading
recording_thread = None
stop_recording_flag = False

def record_voice(filename, samplerate=22050, channels=1):
    global stop_recording_flag
    stop_recording_flag = False
    audio_data = []
    def callback(indata, frames, time, status):
        if status:
            print(status)
        audio_data.append(indata.copy())
        if stop_recording_flag:
            raise sd.CallbackStop()
    with sd.InputStream(samplerate=samplerate, channels=channels, callback=callback):
        sd.sleep(1000000)
    import numpy as np
    audio = np.concatenate(audio_data, axis=0)
    sf.write(filename, audio, samplerate)
def start_record_thread(filename):
    global recording_thread
    recording_thread = threading.Thread(target=record_voice, args=(filename,))
    recording_thread.start()
def stop_record():
    global stop_recording_flag
    stop_recording_flag = True
    if recording_thread:
        recording_thread.join()