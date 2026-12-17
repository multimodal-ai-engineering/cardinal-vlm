"""Beat times for cutting: from the user's music track, or a fixed tempo.

With `--music`, ffmpeg decodes the track to mono samples (any format ffmpeg reads,
no extra audio libraries), and librosa's dynamic-programming beat tracker finds the
beats. librosa is ISC-licensed; aubio is GPL-3 and is not used.

Without music, beats fall on a fixed tempo (config.toml film.fixed_bpm) and the
film has no audio.

A grid always covers `seconds`: when the music is shorter than the film, the grid
continues past its end at the music's median beat interval.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050


@dataclass
class BeatGrid:
    times: np.ndarray  # beat times in seconds, increasing, starting at 0.0
    interval: float  # median seconds between beats
    source: str  # "music" or "fixed"
    music_seconds: float | None = None

    def beats_for(self, seconds: float) -> int:
        """How many beats come closest to a wanted duration (at least one)."""
        return max(1, round(seconds / self.interval))


def fixed_grid(bpm: float, seconds: float) -> BeatGrid:
    interval = 60.0 / bpm
    times = np.arange(0.0, seconds + 4 * interval, interval)
    return BeatGrid(times, interval, "fixed")


def decode_audio(path: Path, seconds: float) -> np.ndarray:
    """Mono float32 samples at SAMPLE_RATE, at most `seconds` long."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-t", f"{seconds:.2f}", "-vn",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


def music_grid(path: Path, seconds: float) -> BeatGrid:
    import librosa

    samples = decode_audio(path, seconds)
    music_seconds = len(samples) / SAMPLE_RATE
    _, beats = librosa.beat.beat_track(y=samples, sr=SAMPLE_RATE, units="time")
    beats = np.asarray(beats, dtype=np.float64)
    if len(beats) < 4:
        # Too few beats to trust (speech, silence, ambient music): fall back to a
        # steady grid, but keep the audio.
        grid = fixed_grid(100.0, seconds)
        return BeatGrid(grid.times, grid.interval, "fixed", music_seconds)
    interval = float(np.median(np.diff(beats)))
    # The film starts at 0, which may be before the first detected beat.
    times = np.concatenate([[0.0], beats[beats > interval / 2]])
    if times[-1] < seconds + 4 * interval:
        extra = np.arange(times[-1] + interval, seconds + 4 * interval, interval)
        times = np.concatenate([times, extra])
    return BeatGrid(times, interval, "music", music_seconds)


def beat_grid(music: Path | None, seconds: float, fixed_bpm: float) -> BeatGrid:
    if music is None:
        return fixed_grid(fixed_bpm, seconds)
    return music_grid(music, seconds)
