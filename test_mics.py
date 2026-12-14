import serial
import numpy as np
import wave

PORT = 'COM3'
BAUD = 1500000
SAMPLE_RATE = 16000
DURATION = 5
TOTAL_FRAMES = SAMPLE_RATE * DURATION

# Opening the serial port automatically resets the ESP32 to start a fresh 5s recording
ser = serial.Serial(PORT, BAUD, timeout=5)
print("Waiting for ESP32 'MIC3' header...")

# Scan incoming bytes until we see b'MIC3'
window = bytearray()
while True:
    b = ser.read(1)
    if not b:
        raise TimeoutError("Timed out waiting for MIC3 header. Press EN button on ESP32.")
    window.extend(b)
    if len(window) > 4:
        window.pop(0)
    if bytes(window) == b'MIC3':
        break

print("Recording 5 seconds from all 3 microphones... Speak now!")

# 3 channels * 2 bytes (int16) = 6 bytes per frame
bytes_needed = TOTAL_FRAMES * 3 * 2
raw_data = bytearray()

while len(raw_data) < bytes_needed:
    chunk = ser.read(min(8192, bytes_needed - len(raw_data)))
    if not chunk:
        break
    raw_data.extend(chunk)

ser.close()

# Unpack interleaved [M1, M2, M3, M1, M2, M3...] into 3 separate arrays
samples = np.frombuffer(raw_data, dtype=np.int16)
frames = len(samples) // 3
audio = samples[:frames * 3].reshape((frames, 3))

for ch in range(3):
    filename = f"mic{ch + 1}.wav"
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio[:, ch].tobytes())
    print(f"Saved {filename} (Peak amplitude: {np.max(np.abs(audio[:, ch]))})")
