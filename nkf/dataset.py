import os
import glob
import random
import numpy as np
import torch
import soundfile as sf
from torch.utils.data import Dataset


def find_wav_files(root):
    return sorted(glob.glob(os.path.join(root, '**', '*.wav'), recursive=True))


class AECSyntheticDataset(Dataset):
    """Online AEC training data generator.

    Two modes:
      1. Pure simulation (--data_root '' or 'synthetic'): generates farend/nearend
         as filtered white noise (no external files needed).
      2. Real files: loads wav files from data_root for farend/nearend speech.

    In both modes:
      - RIR is random white Gaussian noise
      - SER sampled from [-5, 5] dB
      - 50% zero-init, 50% random-init for echo path
    """

    def __init__(self, data_root='', sr=16000, segment_length=10.0,
                 farend_duration=1.0, nearend_range=(0.5, 1.0),
                 ser_range=(-5, 5), L=4):
        super().__init__()
        self.sr = sr
        self.L = L
        self.ser_range = ser_range
        self.nearend_range = nearend_range
        self.farend_duration = farend_duration
        self.segment_samples = int(segment_length * sr)
        self.pure_synthetic = (not data_root or data_root.lower() == 'synthetic')

        if self.pure_synthetic:
            print(f"[Dataset] Pure synthetic mode, {segment_length}s segments")
        else:
            all_wavs = find_wav_files(data_root)
            if not all_wavs:
                raise ValueError(f"No wav files found under {data_root}")
            # Filter out LFS pointer files (< 1KB)
            all_wavs = [f for f in all_wavs if os.path.getsize(f) > 200]
            self.farend_wavs = [f for f in all_wavs
                                if 'farend_speech' in f]
            self.nearend_wavs = [f for f in all_wavs
                                 if 'nearend_speech' in f]
            self.echo_wavs = [f for f in all_wavs
                              if 'echo_signal' in f]
            self.mic_wavs = [f for f in all_wavs
                             if 'nearend_mic_signal' in f]
            if not self.farend_wavs:
                self.farend_wavs = [f for f in all_wavs
                                    if 'farend' in os.path.basename(f).lower()]
            if not self.nearend_wavs:
                self.nearend_wavs = [f for f in all_wavs
                                     if 'nearend' in os.path.basename(f).lower()]
            print(f"[Dataset] {len(self.farend_wavs)} farend, "
                  f"{len(self.nearend_wavs)} nearend, "
                  f"{len(self.echo_wavs)} echo, "
                  f"{len(self.mic_wavs)} mic files")

    def __len__(self):
        return 10000

    def _synth_speech_like(self, n_samples):
        """Generate speech-like signal: modulated filtered noise."""
        # Baseband noise filtered to speech-like spectrum
        noise = np.random.randn(n_samples + 1024).astype(np.float32)
        # Simple LPF via cumulative sum (approximates speech spectral shape)
        filtered = np.cumsum(noise) * 0.01
        # Amplitude modulation with random onset/offset envelope
        envelope = np.ones(n_samples + 1024, dtype=np.float32)
        for _ in range(random.randint(2, 6)):
            on = random.randint(0, n_samples)
            off = on + random.randint(int(0.05 * self.sr), int(0.3 * self.sr))
            off = min(off, n_samples + 1024)
            fade = min(int(0.01 * self.sr), (off - on) // 2)
            envelope[on:on + fade] = np.linspace(0, 1, fade)
            envelope[on + fade:off - fade] = 1.0
            envelope[off - fade:off] = np.linspace(1, 0, fade)
        signal = filtered * envelope
        signal = signal[:n_samples]
        signal = signal / (np.max(np.abs(signal)) + 1e-8) * random.uniform(0.1, 1.0)
        return signal

    def _load_random_segment(self, file_list, duration_samples):
        path = random.choice(file_list)
        data, sr = sf.read(path, dtype='float32')
        if sr != self.sr:
            raise ValueError(f"Expected sr={self.sr}, got {sr}")
        if len(data) < duration_samples:
            data = np.tile(data, (duration_samples // len(data)) + 1)
        start = random.randint(0, len(data) - duration_samples)
        return data[start:start + duration_samples]

    def __getitem__(self, idx):
        total = self.segment_samples

        # Use pre-matched AEC data if echo/mic wavs are available
        has_matched = (hasattr(self, 'echo_wavs') and self.echo_wavs
                       and hasattr(self, 'mic_wavs') and self.mic_wavs)

        if has_matched:
            # Pick a random matched set
            i = random.randint(0, min(len(self.farend_wavs),
                                       len(self.echo_wavs),
                                       len(self.nearend_wavs),
                                       len(self.mic_wavs)) - 1)
            farend_data, _ = sf.read(self.farend_wavs[i], dtype='float32')
            echo_data, _ = sf.read(self.echo_wavs[i], dtype='float32')
            nearend_data, _ = sf.read(self.nearend_wavs[i], dtype='float32')
            mic_data, _ = sf.read(self.mic_wavs[i], dtype='float32')

            # Random segment
            slen = min(len(farend_data), len(echo_data),
                       len(nearend_data), len(mic_data), total)
            start = random.randint(0, max(0, slen - 1))

            farend_full = np.zeros(total, dtype=np.float32)
            echo_full = np.zeros(total, dtype=np.float32)
            nearend_full = np.zeros(total, dtype=np.float32)
            mic_full = np.zeros(total, dtype=np.float32)

            cut = min(slen - start, total)
            farend_full[:cut] = farend_data[start:start+cut]
            echo_full[:cut] = echo_data[start:start+cut]
            nearend_full[:cut] = nearend_data[start:start+cut]
            mic_full[:cut] = mic_data[start:start+cut]

            return {
                'mic': torch.from_numpy(mic_full),
                'farend': torch.from_numpy(farend_full),
                'echo': torch.from_numpy(echo_full),
                'nearend': torch.from_numpy(nearend_full),
            }

        if self.pure_synthetic:
            farend_len = int(self.farend_duration * self.sr)
            farend = self._synth_speech_like(farend_len)
            nearend_len = int(random.uniform(*self.nearend_range) * self.sr)
            nearend = self._synth_speech_like(nearend_len)
        else:
            farend_len = int(self.farend_duration * self.sr)
            farend = self._load_random_segment(self.farend_wavs, farend_len)
            nearend_len = int(random.uniform(*self.nearend_range) * self.sr)
            nearend = self._load_random_segment(self.nearend_wavs, nearend_len)

        # Random RIR
        rir_len = self.L * 256  # L * hop_size
        rir = np.random.randn(rir_len).astype(np.float32)
        rir = rir / (np.linalg.norm(rir) + 1e-8)

        # Echo
        echo = np.convolve(farend, rir)[:len(farend)]

        # Scale nearend for target SER
        echo_power = np.mean(echo ** 2) + 1e-10
        nearend_power = np.mean(nearend ** 2) + 1e-10
        target_ser = random.uniform(*self.ser_range)
        nearend *= np.sqrt(echo_power / nearend_power * 10 ** (-target_ser / 10))

        # Assemble full segment
        echo_full = np.zeros(total, dtype=np.float32)
        farend_full = np.zeros(total, dtype=np.float32)
        nearend_full = np.zeros(total, dtype=np.float32)

        el = min(len(echo), total)
        echo_full[:el] = echo[:el]
        fl = min(len(farend), total)
        farend_full[:fl] = farend[:fl]

        ne_start = random.randint(0, max(0, total - len(nearend)))
        ne_end = ne_start + min(len(nearend), total - ne_start)
        nearend_full[ne_start:ne_end] = nearend[:ne_end - ne_start]

        mic = echo_full + nearend_full

        return {
            'mic': torch.from_numpy(mic),
            'farend': torch.from_numpy(farend_full),
            'echo': torch.from_numpy(echo_full),
            'nearend': torch.from_numpy(nearend_full),
        }
