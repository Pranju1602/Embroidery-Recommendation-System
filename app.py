"""
Embroidery Design Similarity Search
Upload an SVG or XML embroidery design → get similar designs from dataset
"""

import streamlit as st
import numpy as np
import fitz
from PIL import Image
import io
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import render_xml_to_array, extract_features, IMG_SIZE
from index import search

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Embroidery Similarity Search",
    page_icon="🧵",
    layout="wide"
)

st.title("🧵 Embroidery Design Similarity Search")
st.markdown("Upload an SVG or XML embroidery design to find similar ones from the dataset.")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Number of results", min_value=3, max_value=20, value=8)
    st.markdown("---")
    st.markdown("**Supported formats:** `.svg`, `.xml`")
    st.markdown("Both SVG and XML (SVG-based) files work!")


def load_index():
    idx_dir = Path("outputs/index")
    if not (idx_dir / "pca.pkl").exists():
        return False
    return True


def render_path_to_pil(file_path: str) -> Image.Image | None:
    """Render an XML/SVG file path to PIL Image."""
    arr = render_xml_to_array(file_path)
    if arr is None:
        return None
    return Image.fromarray(arr)


def render_bytes_to_array(file_bytes: bytes, suffix: str) -> np.ndarray | None:
    """Render uploaded file bytes to numpy array."""
    try:
        # Write to temp file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        arr = render_xml_to_array(tmp_path)
        os.unlink(tmp_path)
        return arr
    except Exception as e:
        st.error(f"Render error: {e}")
        return None


# ── Index check ───────────────────────────────────────────────────────────────
if not load_index():
    st.error("⚠️ Index not built yet! Please run `setup.py` first.")
    st.code("python setup.py SVG", language="bash")
    st.stop()

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload your embroidery design",
    type=["svg", "xml"],
    help="Upload an SVG or XML embroidery design file"
)

if uploaded is not None:
    suffix = "." + uploaded.name.split(".")[-1].lower()
    file_bytes = uploaded.read()

    col1, col2 = st.columns([1, 3])

    with col1:
        st.subheader("📤 Your Design")
        arr = render_bytes_to_array(file_bytes, suffix)
        if arr is None:
            st.error("Could not render the uploaded file.")
            st.stop()

        pil_img = Image.fromarray(arr)
        st.image(pil_img, caption=uploaded.name, use_container_width=True)

    with col2:
        st.subheader(f"🔍 Top {top_k} Similar Designs")

        with st.spinner("Extracting features and searching..."):
            query_feats = extract_features(arr)
            results = search(query_feats, top_k=top_k)

        if not results:
            st.warning("No results found.")
        else:
            # Display in a grid
            cols_per_row = 4
            rows = [results[i:i+cols_per_row] for i in range(0, len(results), cols_per_row)]

            for row in rows:
                cols = st.columns(len(row))
                for col, (path, score) in zip(cols, row):
                    result_arr = render_xml_to_array(path)
                    if result_arr is not None:
                        result_pil = Image.fromarray(result_arr)
                        filename = Path(path).name
                        col.image(result_pil, use_container_width=True)
                        col.caption(f"**{filename}**\nSimilarity: `{score:.3f}`")

else:
    # Show some dataset samples when nothing uploaded
    st.info("👆 Upload a design above to find similar embroidery patterns!")

    idx_paths_file = Path("outputs/index/paths.pkl")
    if idx_paths_file.exists():
        import pickle
        with open(idx_paths_file, "rb") as f:
            all_paths = pickle.load(f)

        st.markdown(f"**Dataset:** {len(all_paths)} embroidery designs indexed")

        st.subheader("📚 Sample Designs from Dataset")
        sample_paths = all_paths[:8]
        cols = st.columns(4)
        for i, path in enumerate(sample_paths):
            arr = render_xml_to_array(path)
            if arr is not None:
                pil = Image.fromarray(arr)
                cols[i % 4].image(pil, caption=Path(path).name)