# Q-Muse

Q-Muse is an interactive music-recommendation research prototype. It compares a
PennyLane quantum-fidelity similarity kernel with two classical baselines—cosine
similarity and the radial basis function (RBF) kernel—and shows how those scores
can be used to rank songs.

The app is built with Streamlit and Plotly. Its interface uses a dark navy and
violet theme and includes catalogue exploration, audio-feature inspection,
quantum-circuit visualization, pairwise similarity exploration, and
recommendation evaluation.

> **Research limitation:** the active catalogue's audio descriptors are generated
> from genre and mood profiles; they are not measured from the listed songs'
> recordings. Uploaded audio is analyzed with Librosa. The displayed evaluation
> uses shared genre as a relevance proxy, not real user feedback. Results are
> illustrative and do not establish that the quantum method is more accurate or
> useful than the classical methods.

## Contents

- [Requirements](#requirements)
- [Install and run](#install-and-run)
- [Using the dashboard](#using-the-dashboard)
- [Data and feature pipeline](#data-and-feature-pipeline)
- [Similarity methods](#similarity-methods)
- [Recommendation and evaluation](#recommendation-and-evaluation)
- [Project structure](#project-structure)
- [Limitations and next steps](#limitations-and-next-steps)

## Requirements

- Python 3.10 or later
- The packages listed in [`requirements.txt`](requirements.txt)
- A browser to open the local Streamlit dashboard

The project runs the quantum circuits locally with PennyLane's `default.qubit`
simulator. It does not require access to a quantum computer or cloud quantum
service.

## Install and run

### Windows PowerShell

From the project root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run interface\app.py
```

If `.venv` already exists, skip the first command. Streamlit prints a local URL
in the terminal, usually <http://localhost:8501>. To stop the app, press
**Ctrl+C** in the terminal running it.

### macOS or Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run interface/app.py
```

## Using the dashboard

Use the **Workspace** menu in the sidebar to switch between the app's pages.

### Music Explorer

- Browse the 200-song Indian music catalogue and optionally filter by genre.
- Select a song and choose one or more liked songs to use as recommendation
  seeds.
- Upload WAV, MP3, FLAC, or OGG audio, play it in the page, and extract its
  features. Extraction is triggered by the **Extract uploaded-song features**
  button.

### Feature Extraction

Displays tempo, RMS energy, spectral centroid, and zero-crossing rate for the
selected catalogue song or uploaded audio. It also shows the normalized
four-value input vector used by the quantum feature map.

### Quantum Circuit

Visualizes the four-qubit feature map and its gate sequence. The page lets you
select exact statevector evaluation or a measurement-shot setting for its
kernel configuration display.

### Kernel Similarity

Builds and visualizes pairwise catalogue similarity matrices for quantum
fidelity, cosine similarity, and RBF. Select a method and two songs to inspect
their score and feature vectors.

### Recommendations

Compares the top-10 rankings produced by quantum fidelity, cosine, and RBF
similarity. It also reports ranking metrics, catalogue coverage, and quantum
kernel runtime.

## Data and feature pipeline

### Active catalogue

The Streamlit app loads
[`datasets/indian_music_recommendation_dataset_200_songs.csv`](datasets/indian_music_recommendation_dataset_200_songs.csv).
Its fields include song ID, title, singer, duration, genre, and mood. The app
renames these columns internally for display and derives stable demonstration
audio descriptors from the genre and mood using a fixed random seed.

The generated catalogue descriptors are:

| Descriptor | Meaning |
| --- | --- |
| `tempo` | Estimated tempo-like value, in beats per minute |
| `rms` | Root-mean-square energy proxy |
| `spectral_centroid` | Brightness proxy, in hertz |
| `zero_crossing_rate` | Rate of sign changes in the signal proxy |
| `mfcc_1` | First mel-frequency cepstral coefficient |
| `chroma_1` | First chroma component |

Catalogue profiles are synthetic and reproducible; they should not be
interpreted as measurements of the songs.

The repository also includes [`datasets/metadata.csv`](datasets/metadata.csv),
an additional generic sample catalogue used by the `load_demo_features` helper.
The current dashboard uses the Indian music dataset instead.

### Uploaded audio

Librosa loads uploaded audio as mono without forcing a sample rate, then
calculates tempo, RMS, spectral centroid, zero-crossing rate, the mean of the
first MFCC, and the mean of the first chroma component. The uploaded file is
temporarily written for extraction and removed after processing.

Only four descriptors—tempo, RMS, spectral centroid, and zero-crossing rate—are
used as similarity inputs. Those four values are normalized to the `[0, 1]`
range using a MinMaxScaler fitted to the catalogue profiles. MFCC and chroma
are displayed as extracted descriptors but are not part of the current
four-qubit similarity vector.

## Similarity methods

### Quantum fidelity

The quantum feature map encodes four normalized values into four qubits. For
each qubit, it applies an `RY(πx)` rotation followed by an `RZ(πx/2)` rotation,
then entangles adjacent qubits with CNOT gates. The fidelity between profiles
is calculated by preparing one encoded state, applying the adjoint encoding of
the other, and reading the probability of the all-zero state:

`K(a, b) = |⟨φ(b) | φ(a)⟩|²`

The default dashboard kernel uses exact statevector simulation (`shots=None`).
The matrix is symmetric, and its diagonal is set to 1. The computation compares
every unique song pair, so the number of pair evaluations grows quadratically
with catalogue size. Streamlit caches the computed matrices for reuse during a
session.

### Classical baselines

- **Cosine similarity:** compares the angle between two four-feature vectors.
- **RBF kernel:** computes `exp(-γ ||a-b||²)` with `γ = 1.0` in the dashboard.

Both baselines use the same normalized feature inputs as the quantum kernel,
which provides a like-for-like prototype comparison.

## Recommendation and evaluation

For each similarity method, the recommender averages a candidate song's
similarities to the selected liked songs, excludes the liked songs themselves,
and sorts the remaining candidates in descending score order. If an uploaded
audio profile is available, its similarity scores are also considered and
combined with the catalogue-seed scores by taking the larger score per
candidate.

The dashboard reports:

- **Precision@10:** fraction of the first ten recommendations considered
  relevant.
- **Recall@10:** fraction of all proxy-relevant catalogue songs found in the
  first ten.
- **NDCG@10:** ranking-sensitive gain normalized against the ideal ordering.
- **Diversity:** average pairwise cosine distance between recommended feature
  vectors.
- **Catalog coverage:** fraction of catalogue songs appearing across the
  compared recommendation lists.
- **Quantum kernel runtime:** elapsed time for constructing the exact
  catalogue kernel matrix.

For this demonstration, a song is considered relevant when it shares a genre
with a liked song. This is only an illustrative proxy. Use held-out likes,
skips, ratings, or another validated ground truth before drawing recommendation
quality conclusions.

## Project structure

```text
classical/
  baseline_model.py       Standalone RBF similarity helper
  cosine_similarity.py   Cosine similarity matrix helper
  rbf_kernel.py          RBF similarity matrix helper
datasets/
  indian_music_recommendation_dataset_200_songs.csv
  metadata.csv
evaluation/
  comparison.py          Runtime and circuit configuration summary
  metrics.py             Ranking, diversity, and coverage metrics
interface/
  app.py                 Streamlit dashboard and page workflows
preprocessing/
  feature_extraction.py  Catalogue profiles and Librosa extraction
  normalization.py       Feature scaling helpers
quantum/
  feature_map.py         Four-qubit encoding and circuit description
  kernel_matrix.py       NumPy kernel-matrix save/load helpers
  quantum_kernel.py      PennyLane fidelity and matrix implementation
recommendation/
  ranking.py             Similarity aggregation and score preparation
  recommend.py           Top-k ranking
requirements.txt
README.md
```

## Limitations and next steps

- Replace synthetic catalogue feature profiles with descriptors extracted from
  licensed, real audio recordings.
- Evaluate against held-out user interactions rather than genre overlap.
- Validate the recommendation approach with a larger catalogue and appropriate
  baselines.
- Treat the current PennyLane implementation as a local simulator experiment;
  it does not demonstrate a quantum speedup.
- Uploaded audio recommendation quality depends on the match between the
  catalogue's synthetic profiles and the real extracted audio features.
