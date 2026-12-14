#!/usr/bin/env python3
"""
Laptop side of the snapshot firmware (localizer_esp32.ino).

Run:
    python localizer_snapshots.py               # normal mode
    python localizer_snapshots.py --diagnose    # print raw-data diagnostics for 5 snaps
    python localizer_snapshots.py --calibrate   # centre-snap calibration
"""
import argparse
import struct
import sys
import time
import zlib

import numpy as np

PORT = 'COM3'
BAUD = 1500000
CALIBRATE = False         
DIAGNOSE = False 

# Mic_geometry
MIC_SPACING_M = 0.0596
SPEED_OF_SOUND = 343.0
MAX_TAU = (MIC_SPACING_M / SPEED_OF_SOUND) * 1.35              
R_OVER_C = (MIC_SPACING_M / np.sqrt(3)) / SPEED_OF_SOUND   

MIC_DEG = np.array([30.0, 150.0, 270.0])          
U = np.c_[np.cos(np.radians(MIC_DEG)), np.sin(np.radians(MIC_DEG))]
PAIRS = [(0, 1), (0, 2), (1, 2)]
D = np.array([U[i] - U[j] for i, j in PAIRS])

CAL_OFFSET_SAMPLES = np.array([-1.56, 0.88, 2.62])

GCC_BAND = (100, 15000)
INTERP = 16
MIN_PEAK_RATIO = 6.0
MAX_RESIDUAL_SAMPLES = 1.5
MAX_NORM_RATIO = 2.2
MIN_NORM_RATIO = 0.10

# Intended order -> magic, seq, sample_rate, frames, peak, adler32  (20 bytes)
HDR = struct.Struct('<4sIIHHI')
REJECT_BYTE = 255


def gcc_phat(a, b, fs):
    """tau > 0 if sound reaches a BEFORE b. Returns (tau_seconds, peak_ratio)."""
    n = len(a) + len(b)
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = A * np.conj(B)
    R /= (np.abs(R) + 1e-12)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    R[(f < GCC_BAND[0]) | (f > GCC_BAND[1])] = 0
    cc = np.abs(np.fft.irfft(R, n=INTERP * n))
    m = int(INTERP * fs * MAX_TAU) + INTERP
    win = np.concatenate((cc[-m:], cc[:m + 1]))
    k = int(np.argmax(win))
    return -(k - m) / float(INTERP * fs), win[k] / (np.median(cc) + 1e-12)


def measure_taus(window, fs):
    window = window - window.mean(axis=0)
    taus, peaks = np.zeros(3), np.zeros(3)
    for k, (i, j) in enumerate(PAIRS):
        taus[k], peaks[k] = gcc_phat(window[:, i], window[:, j], fs)
    return taus - CAL_OFFSET_SAMPLES / fs, peaks


def wide_lags(a, b, fs, band=(100, 15000), maxlag=40, interp=4):
    """Best two correlation peaks over +-maxlag samples (far wider than the physical +-7.7), as delays in samples."""
    n = len(a) + len(b)
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = A * np.conj(B)
    R /= (np.abs(R) + 1e-12)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    R[(f < band[0]) | (f > band[1])] = 0
    cc = np.abs(np.fft.irfft(R, n=interp * n))
    m = maxlag * interp
    win = np.concatenate((cc[-m:], cc[:m + 1]))
    lag = -(np.arange(len(win)) - m) / interp
    med = np.median(cc) + 1e-12
    k1 = int(np.argmax(win))
    k2 = int(np.argmax(np.where(np.abs(lag - lag[k1]) > 4, win, 0)))
    return (lag[k1], win[k1] / med), (lag[k2], win[k2] / med)


def diagnose(window, fs):
    w = window - window.mean(axis=0)
    print("  mic    peak  clipped  onset(sample index)   <- for a snap above the centre, onsets should match within ~2")
    for ch in range(3):
        x = np.abs(w[:, ch])
        print(f"  {ch + 1}   {x.max():6.0f}  {int((np.abs(window[:, ch]) >= 32000).sum()):6d}  {int(np.argmax(x > 0.2 * x.max())):8d}")
    for i, j in PAIRS:
        (l1, r1), (l2, r2) = wide_lags(w[:, i], w[:, j], fs)
        print(f"  pair {i + 1}-{j + 1}: best delay {l1:+6.1f} smp (ratio {r1:5.1f}) | runner-up {l2:+6.1f} smp (ratio {r2:5.1f})   [physical limit +-7.7]")


def metrics(taus, peaks, fs):
    vec, *_ = np.linalg.lstsq(D, taus, rcond=None)
    return {
        'peak': float(peaks.min()),
        'resid': float((taus[0] + taus[2] - taus[1]) * fs),                
        'maxtau_us': float(np.max(np.abs(taus)) * 1e6),                   
        'norm': float(np.linalg.norm(vec) / R_OVER_C),                     
        'angle': float(np.degrees(np.arctan2(vec[1], vec[0])) % 360),
    }


def fmt(m):
    return f"peak {m['peak']:.1f}, resid {m['resid']:+.2f} smp, tau {m['maxtau_us']:.0f} us, norm {m['norm']:.2f}"


def taus_to_angle(taus, peaks, fs):
    """Returns (angle_deg or None, info). None = rejected."""
    if peaks.min() < MIN_PEAK_RATIO:
        return None, f"weak correlation (peak ratio {peaks.min():.1f})"
    if np.max(np.abs(taus)) > 1.15 * MAX_TAU:
        return None, f"impossible delay ({np.max(np.abs(taus)) * 1e6:.0f} us)"
    resid = (taus[0] + taus[2] - taus[1]) * fs
    if abs(resid) > MAX_RESIDUAL_SAMPLES:
        return None, f"inconsistent delays (residual {resid:+.2f} samples)"
    vec, *_ = np.linalg.lstsq(D, taus, rcond=None)
    ratio = np.linalg.norm(vec) / R_OVER_C
    if ratio > MAX_NORM_RATIO:
        return None, f"delays too large for the array (norm ratio {ratio:.2f})"
    if ratio < MIN_NORM_RATIO:
        return None, f"source nearly overhead (norm ratio {ratio:.2f})"
    angle = float(np.degrees(np.arctan2(vec[1], vec[0])) % 360)
    return angle, f"peak {peaks.min():.1f}, resid {resid:+.2f} smp, norm {ratio:.2f}"


class PacketReader:
    """Finds 'SNAP' / 'RDY!' markers in the byte stream and verifies a checksum, so boot garbage,
    a dropped byte or a truncated packet can never desync us or produce a bogus angle."""

    def __init__(self, ser):
        self.ser = ser
        self.buf = bytearray()
        self.corrupt = 0

    def _try_parse(self):
        """Parse whatever is already buffered. Returns an event, or None if more bytes are needed."""
        while True:
            hits = [i for i in (self.buf.find(b'SNAP'), self.buf.find(b'RDY!')) if i >= 0]
            if not hits:
                del self.buf[:-3]                                  
                return None
            del self.buf[:min(hits)]
            if self.buf[:4] == b'RDY!':
                del self.buf[:4]
                return 'ready', None
            if len(self.buf) < HDR.size:
                return None
            _, seq, fs, frames, peak, csum = HDR.unpack(bytes(self.buf[:HDR.size]))
            if not (4000 <= fs <= 96000 and 0 < frames <= 8192):  
                del self.buf[:4]
                continue
            total = HDR.size + frames * 3 * 2
            if len(self.buf) < total:
                return None
            payload = bytes(self.buf[HDR.size:total])
            if zlib.adler32(payload) != csum:                      
                self.corrupt += 1
                del self.buf[:4]
                continue
            del self.buf[:total]
            data = np.frombuffer(payload, dtype='<i2').reshape(frames, 3)
            return 'snap', (seq, fs, peak, data.astype(np.float32))

    def next_event(self):
        """Blocks until something arrives. Returns ('ready', None) or ('snap', (seq, fs, peak, window))."""
        while True:
            ev = self._try_parse()
            if ev is not None:
                return ev
            chunk = self.ser.read(max(1, self.ser.in_waiting))
            if chunk:
                self.buf.extend(chunk)

def main():
    import serial

    ap = argparse.ArgumentParser()
    ap.add_argument('--calibrate', action='store_true')
    args, _ = ap.parse_known_args()           
    calibrate = args.calibrate or CALIBRATE
    diagnose_mode = ('--diagnose' in sys.argv) or DIAGNOSE

    ser = serial.Serial(PORT, BAUD, timeout=0.2)
    reader = PacketReader(ser)
    print("Waiting for the ESP32 (press EN on the board if it is already running)...")
    if diagnose_mode:
        print("DIAGNOSE MODE: snap 5 times ~20 cm directly above the centre of the board, 1-2 s apart.")
    elif calibrate:
        print("CALIBRATION MODE: snap 10 times ~20 cm directly above the centre of the board, 1-2 s apart.")

    cal, saved = [], []
    try:
        while True:
            kind, payload = reader.next_event()
            if kind == 'ready':
                print("ESP32 ready (noise floor measured). Go ahead.")
                continue

            seq, fs, peak, window = payload
            t0 = time.perf_counter()

            if diagnose_mode:
                ser.write(bytes([REJECT_BYTE]))
                saved.append(window)
                print(f"\nsnapshot {len(saved)}/5 (seq {seq}, fs {fs}):")
                diagnose(window, fs)
                if len(saved) >= 5:
                    np.savez('diag_snaps.npz', *saved)
                    print("\nSaved diag_snaps.npz. Copy the text above (and the file if you can) back to me.")
                    return
                continue
            taus, peaks = measure_taus(window, fs)

            if calibrate:
                ser.write(bytes([REJECT_BYTE]))
                raw = taus * fs + CAL_OFFSET_SAMPLES                    # raw offsets in samples
                if peaks.min() < MIN_PEAK_RATIO:
                    print(f"  snap rejected (peak ratio {peaks.min():.1f}), try again")
                elif np.max(np.abs(raw)) > 6.0:
                    print(f"  snap rejected: offsets {np.round(raw, 1)} are implausibly large for an overhead snap "
                          f"(run with --diagnose to see why)")
                else:
                    cal.append(raw)
                    print(f"  snap {len(cal)}/10: offsets (smp) {np.round(raw, 2)}")
                if len(cal) >= 10:
                    c = np.array(cal)
                    print("\nmedian offsets (samples):", np.round(np.median(c, axis=0), 2))
                    print("std (samples)            :", np.round(c.std(axis=0), 2))
                    print("\nPaste into the script, set CALIBRATE = False, and rerun:")
                    print(f"CAL_OFFSET_SAMPLES = np.array({np.round(np.median(c, axis=0), 2).tolist()})")
                    print("(std above ~0.3 samples means the snaps or the sync are not repeatable)")
                    return
                continue

            angle, info = taus_to_angle(taus, peaks, fs)
            m = metrics(taus, peaks, fs)
            # if angle is None and PERMISSIVE:
            #     angle, info = m['angle'], f"FORCED ({info})"
            if angle is None:
                ser.write(bytes([REJECT_BYTE]))
                print(f"[reject #{seq}] {info} | {fmt(m)} | snap peak {peak}")
                continue

            if angle <= 180:
                servo, zone = int(round(angle)), "FRONT"
            else:
                servo, zone = (180 if angle < 270 else 0), "REAR "
            ser.write(bytes([int(np.clip(servo, 0, 180))]))
            dt_ms = (time.perf_counter() - t0) * 1000
            print(f"[{zone}] #{seq} angle {angle:5.1f} -> servo {servo:3d} | peak {peak:6d} | {info} | {dt_ms:.0f} ms")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    sys.exit(main())