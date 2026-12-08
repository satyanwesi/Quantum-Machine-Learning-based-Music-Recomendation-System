from pathlib import Path
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tempo",
    "rms",
    "spectral_centroid",
    "zero_crossing_rate",
    "mfcc_1",
    "chroma_1",
]


def load_demo_features(metadata_path: Path | str) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path)
    seed = 42
    rng = np.random.default_rng(seed)

    genre_profiles = {
        "Ambient": (82, 0.30, 1200, 0.045),
        "Electronic": (118, 0.72, 2800, 0.105),
        "Dream Pop": (104, 0.55, 2100, 0.075),
        "Indie": (112, 0.58, 2400, 0.085),
        "Pop": (126, 0.68, 3100, 0.118),
        "Synthpop": (122, 0.66, 3000, 0.112),
        "Chillout": (92, 0.45, 1700, 0.055),
        "Jazz": (108, 0.52, 1900, 0.068),
        "Folk": (98, 0.48, 1600, 0.052),
        "Funk": (116, 0.74, 2600, 0.098),
        "Rock": (132, 0.80, 3300, 0.140),
        "Disco": (124, 0.76, 2900, 0.125),
        "Lo-fi": (88, 0.42, 1500, 0.048),
        "Soul": (96, 0.61, 2000, 0.071),
        "Post-Rock": (102, 0.64, 2200, 0.066),
        "Alternative": (128, 0.69, 3150, 0.130),
        "House": (128, 0.79, 3400, 0.150),
    }

    rows = []
    for _, track in metadata.iterrows():
        tempo, rms, centroid, zcr = genre_profiles.get(
            track["genre"], (110, 0.55, 2200, 0.080)
        )
        rows.append({
            "tempo": tempo + rng.normal(0, 7),
            "rms": np.clip(rms + rng.normal(0, 0.07), 0.05, 1),
            "spectral_centroid": centroid + rng.normal(0, 300),
            "zero_crossing_rate": np.clip(zcr + rng.normal(0, 0.018), 0.01, 0.25),
            "mfcc_1": rng.normal(-12, 5),
            "chroma_1": np.clip(rng.beta(2.2, 2.0), 0, 1),
        })
    features = pd.DataFrame(rows)
    features.index = metadata["id"]
    return features


def load_indian_music_features(metadata: pd.DataFrame) -> pd.DataFrame:
    """Create stable catalogue descriptors from Indian genre and mood metadata."""
    rng = np.random.default_rng(42)
    genre_profiles = {
        "Bollywood": (112, 0.62, 2300, 0.085),
        "Bollywood Pop": (122, 0.68, 2800, 0.110),
        "Bollywood Rock": (130, 0.76, 3200, 0.135),
        "Bollywood Ghazal": (88, 0.43, 1500, 0.052),
        "Tamil Pop": (126, 0.72, 2900, 0.115),
        "Tamil Folk Pop": (118, 0.67, 2600, 0.105),
        "Tamil Dance Pop": (132, 0.82, 3500, 0.150),
        "Tamil Mass": (138, 0.84, 3600, 0.155),
        "Tamil Dance": (136, 0.80, 3400, 0.145),
        "Tamil Melody": (96, 0.48, 1800, 0.060),
        "Tamil Rock": (140, 0.82, 3700, 0.160),
        "Punjabi": (128, 0.78, 3000, 0.125),
        "Devotional": (82, 0.38, 1350, 0.040),
        "Carnatic": (78, 0.35, 1250, 0.038),
        "Classical": (72, 0.32, 1150, 0.035),
    }
    mood_adjustments = {
        "Romantic": (-8, 0.04, -100, -0.005),
        "Melancholic": (-14, -0.10, -350, -0.018),
        "Sad": (-12, -0.08, -300, -0.015),
        "Energetic": (18, 0.12, 450, 0.025),
        "Party": (20, 0.14, 550, 0.030),
        "Playful": (10, 0.08, 250, 0.015),
        "Powerful": (16, 0.15, 600, 0.032),
        "Aggressive": (22, 0.16, 700, 0.038),
        "Heartbreak": (-16, -0.12, -400, -0.020),
        "Emotional": (-6, -0.02, -180, -0.008),
        "Grand": (6, 0.10, 350, 0.020),
        "Spiritual": (-20, -0.08, -500, -0.025),
    }

    rows = []
    for _, track in metadata.iterrows():
        base = genre_profiles.get(track["genre"], (110, 0.55, 2200, 0.080))
        adjustment = mood_adjustments.get(track["mood"], (0, 0, 0, 0))
        rows.append({
            "tempo": max(50, base[0] + adjustment[0] + rng.normal(0, 4)),
            "rms": float(np.clip(base[1] + adjustment[1] + rng.normal(0, 0.035), 0.05, 1)),
            "spectral_centroid": max(500, base[2] + adjustment[2] + rng.normal(0, 180)),
            "zero_crossing_rate": float(np.clip(base[3] + adjustment[3] + rng.normal(0, 0.008), 0.01, 0.25)),
            "mfcc_1": float(rng.normal(-12, 3)),
            "chroma_1": float(np.clip(rng.beta(2.2, 2.0), 0, 1)),
        })

    features = pd.DataFrame(rows)
    features.index = metadata["id"]
    return features


def extract_audio_features(audio_path: Path | str) -> dict:
    import librosa

    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    if y.size == 0:
        raise ValueError("The uploaded audio file contains no readable samples.")

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    rms = float(np.mean(librosa.feature.rms(y=y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    return {
        "tempo": float(np.asarray(tempo).reshape(-1)[0]),
        "rms": rms,
        "spectral_centroid": centroid,
        "zero_crossing_rate": zcr,
        "mfcc_1": float(np.mean(mfcc[0])),
        "chroma_1": float(np.mean(chroma[0])),
    }
