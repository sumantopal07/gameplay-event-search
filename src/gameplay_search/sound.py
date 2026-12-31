"""Listens to the recording: what kind of sounds, how loud, and what was said."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16000
WINDOW, STEP = 2.0, 1.0  # seconds the sound model hears at once, and how far it moves on


@dataclass(frozen=True)
class Heard:
    label: str  # the sound model's own name, for example "Explosion"
    start: float
    end: float
    score: float


@dataclass(frozen=True)
class Said:
    text: str
    start: float
    end: float


def _threads() -> int:
    return max(1, min(4, (os.cpu_count() or 2) - 1))


class SoundTagger:
    """Names sounds. A small free model (CED) trained on YouTube sounds; runs on the CPU."""

    def __init__(self, folder: Path):
        import sherpa_onnx

        labels = folder / "class_labels_indices.csv"
        model = sherpa_onnx.AudioTaggingModelConfig(
            ced=str(folder / "model.int8.onnx"), num_threads=_threads(), debug=False, provider="cpu"
        )
        self.model = sherpa_onnx.AudioTagging(sherpa_onnx.AudioTaggingConfig(model=model, labels=str(labels), top_k=20))
        with labels.open(newline="", encoding="utf8") as file:
            self.known = {row[-1] for row in csv.reader(file)}

    def listen(self, audio: np.ndarray, start: float, wanted: dict[str, float]) -> list[Heard]:
        """Every wanted sound above its own threshold. `wanted` maps a label to that threshold."""
        out: list[Heard] = []
        size, step = int(WINDOW * RATE), int(STEP * RATE)
        for at in range(0, max(1, len(audio) - step), step):
            piece = audio[at : at + size]
            if len(piece) < RATE // 2 or np.abs(piece).max() < 0.005:
                continue
            stream = self.model.create_stream()
            stream.accept_waveform(RATE, piece)
            for tag in self.model.compute(stream):
                if tag.name in wanted and tag.prob >= wanted[tag.name]:
                    t = start + at / RATE
                    out.append(Heard(tag.name, round(t, 3), round(t + len(piece) / RATE, 3), round(tag.prob, 3)))
        return out


class SpeechReader:
    """Finds speech, then writes it down. Cutscene and phone dialogue end up searchable."""

    def __init__(self, vad: Path, folder: Path):
        import sherpa_onnx

        self.sherpa = sherpa_onnx
        self.vad = sherpa_onnx.VadModelConfig()
        self.vad.silero_vad.model = str(vad)
        self.vad.silero_vad.threshold = 0.55
        self.vad.silero_vad.min_silence_duration = 0.4
        self.vad.silero_vad.min_speech_duration = 0.5
        self.vad.silero_vad.max_speech_duration = 20
        self.vad.sample_rate = RATE
        name = next(folder.glob("*-encoder.int8.onnx")).name.removesuffix("-encoder.int8.onnx")
        self.model = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(folder / f"{name}-encoder.int8.onnx"),
            decoder=str(folder / f"{name}-decoder.int8.onnx"),
            tokens=str(folder / f"{name}-tokens.txt"),
            num_threads=_threads(),
        )

    def write_down(self, audio: np.ndarray, start: float) -> list[Said]:
        vad = self.sherpa.VoiceActivityDetector(self.vad, buffer_size_in_seconds=60)
        out: list[Said] = []

        def take() -> None:
            while not vad.empty():
                piece = np.array(vad.front.samples, dtype=np.float32)
                begin = start + vad.front.start / RATE
                vad.pop()
                stream = self.model.create_stream()
                stream.set_option("max_tokens_per_second", "12")  # the usual 6 cuts off people who talk fast
                stream.accept_waveform(RATE, piece)
                self.model.decode_stream(stream)
                text = stream.result.text.strip()
                if _is_speech(text):
                    out.append(Said(text, round(begin, 2), round(begin + len(piece) / RATE, 2)))

        for at in range(0, len(audio) - 512, 512):
            vad.accept_waveform(audio[at : at + 512])
            if not vad.empty():
                take()
        vad.flush()
        take()
        return out


def _is_speech(text: str) -> bool:
    """Whisper writes "[Music]" or "(static" for noise. Those are not words anyone said."""
    letters = sum(c.isalpha() for c in text)
    return letters >= 4 and text[0] not in "[(*♪" and len(set(text.lower().split())) > 1


def loud_moments(audio: np.ndarray, start: float, at_least: float = 9.0) -> list[tuple[float, float]]:
    """Moments that are suddenly much louder than the ten seconds around them: (time, extra dB)."""
    size = RATE // 10
    n = len(audio) // size
    if n < 20:
        return []
    level = 20 * np.log10(np.sqrt((audio[: n * size].reshape(n, size) ** 2).mean(1)) + 1e-4)
    out: list[tuple[float, float]] = []
    for i in range(n):
        around = np.median(level[max(0, i - 50) : i + 51])
        before = level[max(0, i - 3) : i].mean() if i else level[0]
        extra = level[i] - around
        if extra >= at_least and level[i] - before >= 5 and level[i] > -38:
            t = start + i / 10
            if out and t - out[-1][0] < 1.0:
                continue
            out.append((round(t, 2), round(float(extra), 1)))
    return out


def thuds(audio: np.ndarray, start: float, at_least: float = 8.0) -> list[tuple[float, float]]:
    """Deep thuds below 100 Hz that stand out from the six seconds around them: (time, extra dB).

    A crash or a hard hit always makes one, and sirens, voices and most of the music have nothing that deep.
    """
    slow = audio[: len(audio) // 40 * 40].reshape(-1, 40).mean(1)  # 400 values a second are enough for 100 Hz
    n = len(slow) // 40
    if n < 20:
        return []
    padded = np.concatenate([np.zeros(20, np.float32), slow, np.zeros(80, np.float32)])
    frames = np.lib.stride_tricks.sliding_window_view(padded, 80)[::40][:n]  # 0.2 s long, every 0.1 s
    power = np.abs(np.fft.rfft(frames * np.hanning(80).astype(np.float32), axis=1)) ** 2
    level = 10 * np.log10(power[:, 4:20].sum(1) + 1e-7)  # 20 to 100 Hz
    out: list[tuple[float, float]] = []
    for i in range(5, n):
        extra = level[i] - np.median(level[max(0, i - 30) : i + 31])
        sudden = level[i] - level[i - 4 : i].mean()
        if extra >= at_least and sudden >= 4 and level[i] == level[max(0, i - 3) : i + 4].max():
            out.append((round(start + i / 10, 2), round(float(extra), 1)))
    return out


def sharpen(at: float, end: float, loud: list[tuple[float, float]]) -> float:
    """The sound model only knows the second. The loudness jump inside it gives the exact moment."""
    inside = [t for t, _ in loud if at - 0.3 <= t <= end]
    return inside[0] if inside else at
