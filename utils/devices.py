import sounddevice as sd
def get_active_input_devices():
    return [d['name'] for d in sd.query_devices() if d['max_input_channels'] > 0]

def get_active_output_devices():
    return [d['name'] for d in sd.query_devices() if d['max_output_channels'] > 0]