"""
Agent 12 — Model Visualizer
============================

Streamlit app that takes a .py file containing one or more ML models
and renders an interactive architecture diagram for each.

Usage:
    streamlit run app/main.py
"""

import sys
from pathlib import Path

# Make sibling modules importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
from parser.model_parser import parse_file
from app.visualizer import render_model


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Model Visualizer",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling for the chrome around our component
st.markdown("""
<style>
    /* Match the visualizer's palette */
    .stApp { background: #0e0f12; }
    section[data-testid="stSidebar"] {
        background: #16181d;
        border-right: 1px solid #2a2e38;
    }
    section[data-testid="stSidebar"] * { color: #e8e6e1; }
    h1, h2, h3, h4 { color: #e8e6e1 !important; }
    .stMarkdown, .stText, p, label { color: #e8e6e1 !important; }

    /* Fonts */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Source+Serif+4:wght@400;500&display=swap');

    .app-title {
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 36px;
        font-weight: 400;
        letter-spacing: -0.02em;
        margin-bottom: 0;
    }
    .app-tagline {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        color: #8a8f99;
        margin-top: 4px;
        margin-bottom: 24px;
    }
    .file-pill {
        display: inline-block;
        background: #1c1f26;
        border: 1px solid #2a2e38;
        padding: 4px 10px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        color: #e8e6e1;
        margin-right: 8px;
    }
    .framework-pill {
        display: inline-block;
        background: transparent;
        border: 1px solid #ff6b35;
        color: #ff6b35;
        padding: 4px 10px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-right: 8px;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: transparent;
        border-bottom: 1px solid #2a2e38;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #8a8f99;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        border: 0;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        color: #ff6b35 !important;
        border-bottom: 2px solid #ff6b35;
    }

    /* File uploader */
    [data-testid="stFileUploader"] section {
        background: #16181d;
        border: 1px dashed #2a2e38;
    }

    /* Reduce padding around the embedded component so it feels integrated */
    iframe { border: 1px solid #2a2e38 !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — file input
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="app-title">Model<br>Visualizer</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-tagline">Agent 12 · architecture explorer</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload a .py file",
        type=["py"],
        help="A Python file containing one or more ML model class definitions.",
    )

    st.markdown("---")
    st.markdown(
        '<div style="font-family:\'IBM Plex Mono\',monospace; font-size:10px; '
        'text-transform:uppercase; letter-spacing:0.1em; color:#8a8f99; margin-bottom:8px;">'
        'Try a sample</div>',
        unsafe_allow_html=True,
    )

    # Sample files — prefer the bundled samples/ folder (works on cloud deploys),
    # fall back to the dev environment's /mnt/user-data/uploads/ if that exists.
    samples_dir = ROOT / "samples"
    if not samples_dir.exists():
        samples_dir = Path("/mnt/user-data/uploads")
    if samples_dir.exists():
        sample_files = sorted(samples_dir.glob("*.py"))
        sample_choice = st.selectbox(
            "Sample",
            options=[""] + [f.name for f in sample_files],
            label_visibility="collapsed",
        )
    else:
        sample_choice = ""
        sample_files = []

    st.markdown("---")
    with st.expander("How it works"):
        st.markdown("""
        1. **Parse** — AST-based static analysis extracts model classes, layers, and forward-pass dataflow.
        2. **Render** — each layer becomes a node, colored by its functional category.
        3. **Explore** — click any node to see its parameters and description. Expand `Sequential`/`ModuleList` containers to drill in.
        4. **Tune** — drag hyperparameter sliders to see how the architecture and parameter count would change.

        Supported: PyTorch (`nn.Module`), Keras (`keras.Model`), XGBoost.
        """)

    with st.expander("Layer color legend"):
        legend = [
            ("Linear / Dense",   "#4a9eff"),
            ("Convolutional",    "#ff6b35"),
            ("Recurrent",        "#b87fff"),
            ("Attention / TF",   "#ffb84a"),
            ("Normalization",    "#5fd4a8"),
            ("Activation",       "#7a8090"),
            ("Dropout",          "#4a5060"),
            ("Container",        "#2a2e38"),
            ("XGBoost",          "#ffd54a"),
        ]
        for name, color in legend:
            st.markdown(
                f'<div style="display:flex; align-items:center; gap:10px; margin-bottom:4px;">'
                f'<div style="width:14px; height:3px; background:{color};"></div>'
                f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:11px; color:#e8e6e1;">{name}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Main pane
# ---------------------------------------------------------------------------

# Resolve which file we're parsing
file_path = None
file_name = None
if uploaded is not None:
    # Save to a temp path the parser can read. Use tempfile so this works
    # on Windows (where /tmp doesn't exist) as well as Linux/Mac.
    import tempfile
    tmp = Path(tempfile.gettempdir()) / uploaded.name
    tmp.write_bytes(uploaded.getvalue())
    file_path = tmp
    file_name = uploaded.name
elif sample_choice:
    file_path = samples_dir / sample_choice
    file_name = sample_choice

if file_path is None:
    # Empty state
    st.markdown('<div class="app-title" style="margin-top:12vh; text-align:center;">Drop in a model.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-tagline" style="text-align:center;">'
        'Upload any .py file containing a PyTorch, Keras, or XGBoost model — see its architecture.'
        '</div>',
        unsafe_allow_html=True,
    )

    # Helpful preview of what will happen
    st.markdown("""
    <div style="max-width:640px; margin: 4vh auto; padding: 24px; background:#16181d; border:1px solid #2a2e38;">
    <div style="font-family:'IBM Plex Mono',monospace; font-size:10px; text-transform:uppercase;
                letter-spacing:0.15em; color:#8a8f99; margin-bottom:16px;">What you'll get</div>
    <ul style="font-family:'IBM Plex Sans',sans-serif; font-size:14px; color:#e8e6e1; line-height:1.7;
               padding-left:20px; margin:0;">
      <li>An interactive node graph of every layer in the model.</li>
      <li>Click any layer to see its construction parameters and a plain-language description.</li>
      <li>Expand <code style="color:#ff6b35;">nn.Sequential</code> and <code style="color:#ff6b35;">nn.ModuleList</code>
          containers to drill into nested sub-architectures.</li>
      <li>Live parameter counts that update as you adjust hyperparameter sliders.</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# Parse
result = parse_file(file_path)

# File header
st.markdown(
    f'<div style="margin-bottom:8px;">'
    f'<span class="file-pill">{file_name}</span>'
    f'<span class="framework-pill">{result["framework"]}</span>'
    f'<span class="file-pill">{len(result["models"])} model{"s" if len(result["models"]) != 1 else ""}</span>'
    f'</div>',
    unsafe_allow_html=True,
)

if result["errors"]:
    for err in result["errors"]:
        st.warning(err)

if not result["models"]:
    st.error("No model classes detected in this file. The parser looks for classes "
             "inheriting from `nn.Module`, `keras.Model`, or wrapping `xgb.XGB...`.")
    st.stop()


# If there are multiple models in the file, present them as tabs
if len(result["models"]) == 1:
    render_model(result["models"][0])
else:
    tab_labels = [m["name"] for m in result["models"]]
    tabs = st.tabs(tab_labels)
    for tab, model in zip(tabs, result["models"]):
        with tab:
            render_model(model)


# Bottom: raw class source for inspection
with st.expander("View parsed model JSON"):
    st.json(result, expanded=False)
