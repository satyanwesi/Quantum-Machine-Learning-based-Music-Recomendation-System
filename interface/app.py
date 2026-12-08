from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classical.cosine_similarity import compute_cosine_matrix
from classical.rbf_kernel import compute_rbf_matrix
from evaluation.comparison import timing_summary
from evaluation.metrics import (
    catalog_coverage,
    intra_list_diversity,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from preprocessing.feature_extraction import (
    FEATURE_COLUMNS,
    extract_audio_features,
    load_indian_music_features,
)
from preprocessing.normalization import fit_normalize, normalize_with_scaler
from quantum.feature_map import circuit_description, feature_map
from quantum.quantum_kernel import QuantumFidelityKernel
from recommendation.ranking import external_profile_scores, weighted_scores
from recommendation.recommend import top_k


st.set_page_config(
    page_title="Q-Muse",
    page_icon="Q",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #0b1020;
        color: #e5e7eb;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, 0.9);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a31 0%, #0c1225 100%);
        border-right: 1px solid #27345a;
    }
    [data-testid="stSidebar"] * {
        color: #e5e7eb;
    }
    .block-container {
        padding-top: 1.25rem;
        max-width: 1450px;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #151f3a 0%, #11182e 100%);
        border: 1px solid #303d68;
        border-radius: 12px;
        padding: 14px;
        box-shadow: 0 8px 24px rgba(3, 7, 18, 0.22);
    }
    [data-testid="stMetricValue"] {
        font-size: 1.25rem;
        color: #c4b5fd;
    }
    [data-testid="stMetricLabel"] {
        color: #aab6d3;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #27345a;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        color: #aab6d3;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #ddd6fe;
        border-bottom-color: #8b5cf6;
        background: rgba(139, 92, 246, 0.12);
    }
    [data-testid="stRadio"] [role="radiogroup"] label {
        color: #cbd5e1;
    }
    [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
        color: #ddd6fe;
        background: rgba(139, 92, 246, 0.16);
        border-radius: 8px;
    }
    [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea {
        background: #111a31;
        border-color: #344267;
        color: #f1f5f9;
    }
    [data-baseweb="select"] > div:focus-within,
    [data-testid="stTextInput"] input:focus,
    [data-testid="stNumberInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: #8b5cf6;
        box-shadow: 0 0 0 1px #8b5cf6;
    }
    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        border: 1px solid #6d4bd1;
        border-radius: 9px;
        color: #f5f3ff;
        background: linear-gradient(135deg, #6d4bd1 0%, #4f46a5 100%);
        transition: transform 120ms ease, filter 120ms ease;
    }
    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {
        filter: brightness(1.15);
        transform: translateY(-1px);
    }
    .stDataFrame {
        border: 1px solid #27345a;
        border-radius: 10px;
        overflow: hidden;
    }
    hr {
        border-color: #27345a;
    }
    a {
        color: #a78bfa;
    }
    [data-testid="stPlotlyChart"] {
        border: 1px solid #202b49;
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SELECTED_FEATURE_COLUMNS = ["tempo", "rms", "spectral_centroid", "zero_crossing_rate"]


@st.cache_data
def load_catalog():
    metadata = pd.read_csv(
        ROOT / "datasets" / "indian_music_recommendation_dataset_200_songs.csv",
        encoding="utf-8-sig",
    )
    metadata = metadata.rename(columns={
        "Song_ID": "id",
        "Song_Name": "title",
        "Singer_Name": "artist",
        "Duration": "duration",
        "Genre": "genre",
        "Mood": "mood",
    })
    metadata["album"] = metadata["genre"]
    metadata["year"] = ""
    features = load_indian_music_features(metadata)
    normalized, scaler = fit_normalize(features[SELECTED_FEATURE_COLUMNS])
    return metadata, features, normalized, scaler


metadata, features, normalized, scaler = load_catalog()
quantum_features = normalized[SELECTED_FEATURE_COLUMNS].values

with st.sidebar:
    st.title("Q-Muse")
    st.caption("Quantum Kernel Music Recommendation")
    screen = st.radio(
        "Workspace",
        [
            "Music Explorer",
            "Feature Extraction",
            "Quantum Circuit",
            "Kernel Similarity",
            "Recommendations",
        ],
    )
    st.divider()
    st.caption("Initial configuration")
    st.write("4 qubits | RY/RZ | CNOT")
    st.write("Local PennyLane simulator")
    st.write(f"{len(metadata)} Indian songs")


def track_label(row):
    return f"{row['title']} — {row['artist']}"


def quantum_circuit_figure(values):
    fig = go.Figure()
    y_positions = list(range(3, -1, -1))

    for wire_index, y in enumerate(y_positions):
        fig.add_trace(go.Scatter(
            x=[0, 11],
            y=[y, y],
            mode="lines",
            line=dict(color="#000000", width=1),
            hoverinfo="skip",
        ))
        fig.add_annotation(
            x=-0.25,
            y=y,
            text=f"<b>q{wire_index}</b>",
            showarrow=False,
            font=dict(color="#000000", size=13),
        )

    gate_positions = [1.2, 2.8]
    for wire_index, y in enumerate(y_positions):
        angle = np.pi * float(values[wire_index])
        phase = angle / 2
        fig.add_shape(type="rect", x0=gate_positions[0]-0.48, x1=gate_positions[0]+0.48,
                       y0=y-0.28, y1=y+0.28, line=dict(color="#000000"),
                       fillcolor="#ffffff")
        fig.add_annotation(x=gate_positions[0], y=y, text=f"RY<br>{angle:.2f}",
                           showarrow=False, font=dict(color="#000000", size=10))
        fig.add_shape(type="rect", x0=gate_positions[1]-0.48, x1=gate_positions[1]+0.48,
                       y0=y-0.28, y1=y+0.28, line=dict(color="#000000"),
                       fillcolor="#ffffff")
        fig.add_annotation(x=gate_positions[1], y=y, text=f"RZ<br>{phase:.2f}",
                           showarrow=False, font=dict(color="#000000", size=10))

    cnot_positions = [4.5, 6.2, 7.9]
    for cnot_index, x in enumerate(cnot_positions):
        control = y_positions[cnot_index]
        target = y_positions[cnot_index + 1]
        fig.add_trace(go.Scatter(
            x=[x, x],
            y=[control, target],
            mode="lines",
            line=dict(color="#000000", width=1),
        ))
        fig.add_trace(go.Scatter(
            x=[x, x],
            y=[control, target],
            mode="markers",
            marker=dict(
                size=[12, 18],
                color=["#000000", "#ffffff"],
                symbol=["circle", "circle-open"],
                line=dict(color="#000000", width=2),
            ),
            hoverinfo="skip",
        ))

    fig.update_layout(
        height=360,
        margin=dict(l=35, r=20, t=35, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[-0.5, 11]),
        yaxis=dict(visible=False, range=[-0.8, 3.8]),
        showlegend=False,
        title=dict(text="PennyLane 4-qubit angle encoding", font=dict(color="#111827")),
    )
    return fig


@st.cache_data
def compute_all_kernels(features):
    kernel = QuantumFidelityKernel(qubits=4, shots=None)
    quantum_matrix, elapsed = kernel.matrix(features)
    cosine_matrix = compute_cosine_matrix(features)
    rbf_matrix = compute_rbf_matrix(features, gamma=1.0)
    return quantum_matrix, cosine_matrix, rbf_matrix, elapsed


st.title(screen)

if screen == "Music Explorer":
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Select from the catalogue")
        genre_filter = st.selectbox(
            "Genre",
            ["All genres", *sorted(metadata["genre"].unique())],
        )
        filtered = metadata if genre_filter == "All genres" else metadata[
            metadata["genre"] == genre_filter
        ]
        labels = [track_label(row) for _, row in filtered.iterrows()]
        selected_label = st.selectbox("Song", labels)
        selected_position = int(filtered.index[labels.index(selected_label)])
        track = metadata.loc[selected_position]

        st.markdown(f"### {track['title']}")
        st.caption(f"{track['artist']} · {track['genre']} · {track['mood']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Mood", track["mood"])
        c2.metric("Duration", track["duration"])
        c3.metric("Song ID", track["id"])

        liked_label = st.multiselect(
            "Liked songs",
            labels,
            default=[selected_label],
        )
        st.session_state["liked_positions"] = [
            int(filtered.index[labels.index(label)]) for label in liked_label
        ]
        st.session_state["selected_position"] = selected_position

    with right:
        st.subheader("Upload an audio file")
        upload = st.file_uploader(
            "WAV, MP3, FLAC or OGG",
            type=["wav", "mp3", "flac", "ogg"],
        )
        if upload is not None:
            st.session_state["_upload"] = upload
            st.audio(upload)
            if st.button("Extract uploaded-song features", type="primary"):
                suffix = Path(upload.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(upload.getvalue())
                    tmp_path = tmp.name
                try:
                    extracted = extract_audio_features(tmp_path)
                    uploaded_vector = normalize_with_scaler(
                        extracted,
                        SELECTED_FEATURE_COLUMNS,
                        scaler,
                    )
                    st.session_state["uploaded_features"] = extracted
                    st.session_state["uploaded_quantum_vector"] = uploaded_vector
                    st.success(f"Extracted 6 audio descriptors from {upload.name}")
                except Exception as exc:
                    st.error(f"Audio extraction failed: {exc}")
                finally:
                    Path(tmp_path).unlink(missing_ok=True)

        if "uploaded_features" in st.session_state:
            extracted = st.session_state["uploaded_features"]
            st.dataframe(
                pd.DataFrame([extracted]),
                use_container_width=True,
                hide_index=True,
            )

elif screen == "Feature Extraction":
    st.subheader("Measured audio features")
    if "uploaded_features" in st.session_state:
        raw = pd.Series(st.session_state["uploaded_features"])
        track_title = st.session_state.get("_upload").name
        values = st.session_state["uploaded_quantum_vector"]
        st.caption(f"Uploaded audio profile: {track_title}")
    else:
        position = st.session_state.get("selected_position", 0)
        track = metadata.iloc[position]
        raw = features.iloc[position]
        values = quantum_features[position]
        st.caption(f"Catalogue profile: {track_label(track)}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tempo", f"{raw['tempo']:.1f} BPM")
    c2.metric("Energy / RMS", f"{raw['rms']:.3f}")
    c3.metric("Spectral centroid", f"{raw['spectral_centroid']:.0f} Hz")
    c4.metric("Zero-crossing rate", f"{raw['zero_crossing_rate']:.3f}")

    left, right = st.columns(2)
    with left:
        names = ["Tempo", "RMS", "Spectral centroid", "Zero-crossing"]
        fig = go.Figure(go.Bar(
            x=names,
            y=values,
            marker_color=["#6C63FF", "#8B80FF", "#B6AEFF", "#D6D2FF"],
        ))
        fig.update_layout(
            title="Normalized quantum inputs",
            yaxis=dict(range=[0, 1]),
            template="plotly_dark",
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0f172a",
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Selected feature vector")
        vector = pd.DataFrame({
            "Circuit input": [f"x{i}" for i in range(4)],
            "Music feature": SELECTED_FEATURE_COLUMNS,
            "Normalized value": [round(float(v), 4) for v in values],
        })
        st.dataframe(vector, use_container_width=True, hide_index=True)
        st.caption(
            "Demo catalogue values are generated from seeded genre profiles. "
            "Uploaded files use real Librosa extraction."
        )

elif screen == "Quantum Circuit":
    position = st.session_state.get("selected_position", 0)
    values = st.session_state.get("uploaded_quantum_vector", quantum_features[position])
    st.subheader("4-qubit angle-encoding feature map")

    col1, col2 = st.columns([1.35, 0.65])
    with col1:
        st.plotly_chart(quantum_circuit_figure(values), use_container_width=True)
        with st.expander("PennyLane gate sequence"):
            st.code(circuit_description(values), language="text")

        device = st.session_state.get("qml_device")
        shots = st.slider("Measurement shots", 256, 4096, 1024, 256)
        exact = st.checkbox("Use exact statevector (no sampling)", value=True)
        if exact:
            kernel = QuantumFidelityKernel(qubits=4, shots=None)
        else:
            kernel = QuantumFidelityKernel(qubits=4, shots=shots)

        st.caption(
            f"Backend: {kernel.backend} · Wires: {kernel.qubits} · "
            f"Depth: 8 (RY/RZ plus CNOT layer)"
        )
    with col2:
        st.markdown("### Feature mapping")
        mapping = pd.DataFrame({
            "Qubit": [f"q{i}" for i in range(4)],
            "Feature": SELECTED_FEATURE_COLUMNS,
            "Angle": [f"{np.pi * v:.3f} rad" for v in values],
        })
        st.dataframe(mapping, use_container_width=True, hide_index=True)
        st.info(
            "RY rotates around the Y axis. RZ adds a phase. CNOT gates introduce "
            "feature interactions in the encoded state."
        )

elif screen == "Kernel Similarity":
    st.subheader("Pairwise fidelity kernel")
    with st.spinner("Calculating quantum fidelity matrix..."):
        quantum_matrix, cosine_matrix, rbf_matrix, elapsed = compute_all_kernels(quantum_features)

    labels = [row["title"] for _, row in metadata.iterrows()]
    left, right = st.columns([1.6, 1])
    with left:
        matrix_choice = st.radio(
            "Similarity method",
            ["Quantum fidelity", "Cosine", "RBF"],
            horizontal=True,
        )
        matrix = {
            "Quantum fidelity": quantum_matrix,
            "Cosine": cosine_matrix,
            "RBF": rbf_matrix,
        }[matrix_choice]
        fig = px.imshow(
            matrix,
            x=labels,
            y=labels,
            color_continuous_scale="Purples",
            zmin=0,
            zmax=1,
            aspect="auto",
        )
        fig.update_layout(height=620, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        pos_a = st.selectbox(
            "Song A",
            range(len(labels)),
            format_func=lambda i: labels[i],
            key="matrix_a",
        )
        pos_b = st.selectbox(
            "Song B",
            range(len(labels)),
            index=min(1, len(labels) - 1),
            format_func=lambda i: labels[i],
            key="matrix_b",
        )
        st.metric(matrix_choice, f"{matrix[pos_a, pos_b]:.4f}")
        st.write("**Song A feature vector**")
        st.dataframe(
            pd.DataFrame({
                "Feature": SELECTED_FEATURE_COLUMNS,
                "Value": quantum_features[pos_a].round(4),
            }),
            hide_index=True,
        )
        st.write("**Song B feature vector**")
        st.dataframe(
            pd.DataFrame({
                "Feature": SELECTED_FEATURE_COLUMNS,
                "Value": quantum_features[pos_b].round(4),
            }),
            hide_index=True,
        )
        st.caption(
            "Fidelity is overlap between the encoded quantum states, not an "
            "instruction to judge human musical preference."
        )

elif screen == "Recommendations":
    st.subheader("Top-10 recommendation comparison")
    liked_positions = st.session_state.get("liked_positions")
    if liked_positions is None:
        liked_positions = [st.session_state.get("selected_position", 0)]
    selected_position = st.session_state.get("selected_position", 0)
    liked_positions = [position for position in liked_positions if position != selected_position]
    liked_positions.append(selected_position)

    with st.spinner("Building quantum, cosine and RBF rankings..."):
        quantum_matrix, cosine_matrix, rbf_matrix, elapsed = compute_all_kernels(quantum_features)
        kernel = QuantumFidelityKernel(qubits=4, shots=None)

    exclude = liked_positions
    quantum_scores = weighted_scores(quantum_matrix, liked_positions, exclude)
    cosine_scores = weighted_scores(cosine_matrix, liked_positions, exclude)
    rbf_scores = weighted_scores(rbf_matrix, liked_positions, exclude)

    uploaded_vector = st.session_state.get("uploaded_quantum_vector")
    if uploaded_vector is not None:
        quantum_upload_scores = np.array([
            kernel.fidelity(uploaded_vector, catalog_vector)
            for catalog_vector in quantum_features
        ])
        for index in exclude:
            quantum_upload_scores[index] = -np.inf
        quantum_scores = np.maximum(quantum_scores, quantum_upload_scores)

        cosine_upload_scores = external_profile_scores(
            quantum_features,
            uploaded_vector,
            compute_cosine_matrix,
            exclude,
        )
        cosine_scores = np.maximum(cosine_scores, cosine_upload_scores)

        rbf_upload_scores = external_profile_scores(
            quantum_features,
            uploaded_vector,
            lambda values, reference=None: compute_rbf_matrix(values, gamma=1.0, reference=reference),
            exclude,
        )
        rbf_scores = np.maximum(rbf_scores, rbf_upload_scores)

    rankings = {
        "Quantum fidelity": top_k(quantum_scores),
        "Cosine": top_k(cosine_scores),
        "RBF": top_k(rbf_scores),
    }

    tabs = st.tabs(list(rankings))
    for tab_name, tab in zip(rankings, tabs):
        with tab:
            ranking = rankings[tab_name]
            score_key = {
                "Quantum fidelity": quantum_scores,
                "Cosine": cosine_scores,
                "RBF": rbf_scores,
            }[tab_name]
            rows = []
            for rank, position in enumerate(ranking, start=1):
                track = metadata.iloc[position]
                rows.append({
                    "Rank": rank,
                    "Title": track["title"],
                    "Artist": track["artist"],
                    "Genre": track["genre"],
                    "Mood": track["mood"],
                    "Similarity": round(float(score_key[position]), 4),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Controlled comparison")

    liked_genres = set(metadata.iloc[liked_positions]["genre"])
    relevant_by_proxy = set(
        position
        for position, genre in enumerate(metadata["genre"])
        if genre in liked_genres
    )

    metric_rows = []
    for name, ranking in rankings.items():
        metric_rows.append({
            "Method": name,
            "Precision@10": precision_at_k(ranking, relevant_by_proxy),
            "Recall@10": recall_at_k(ranking, relevant_by_proxy),
            "NDCG@10": ndcg_at_k(ranking, relevant_by_proxy),
            "Diversity": intra_list_diversity(ranking, quantum_features),
        })
    metrics = pd.DataFrame(metric_rows)
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.caption(
        "Evaluation relevance is a documented genre proxy in this demo: tracks "
        "sharing a liked track's genre are relevant. Replace this proxy with held-out "
        "likes, skips or ratings before research conclusions."
    )

    timing = timing_summary(
        quantum_seconds=elapsed,
        circuit_depth=8,
        shots=None,
    )
    timing["Catalog coverage"] = round(
        catalog_coverage(list(rankings.values()), len(metadata)),
        4,
    )
    st.json(timing)
