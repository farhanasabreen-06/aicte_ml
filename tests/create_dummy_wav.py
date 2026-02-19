import numpy as np
import scipy.io.wavfile as wav

def create_dummy_wav(filename="test.wav", duration=1):
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    # Generate a simple 440 Hz sine wave
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    wav.write(filename, sample_rate, (audio * 32767).astype(np.int16))
    print(f"Created {filename}")

if __name__ == "__main__":
    create_dummy_wav()
