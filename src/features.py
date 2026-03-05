"""
Feature extraction for embroidery XML/SVG files.
XML files are SVG format - rendered using PyMuPDF (fitz).
"""

import os
import pickle
import numpy as np
import fitz  # PyMuPDF
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2gray
from skimage.measure import moments, moments_hu
from skimage import img_as_float
from tqdm import tqdm
import multiprocessing as mp
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE = (128, 128)   # render size (embroidery designs are detailed, use 128)
OUTPUTS  = Path("outputs")
FEAT_DIR = OUTPUTS / "features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)


def render_xml_to_array(xml_path: str) -> np.ndarray | None:
    """Render an XML (SVG) file to a numpy array using PyMuPDF."""
    try:
        doc = fitz.open(xml_path)
        page = doc[0]
        # Scale to target size
        w, h = page.rect.width, page.rect.height
        zoom_x = IMG_SIZE[0] / w if w > 0 else 1
        zoom_y = IMG_SIZE[1] / h if h > 0 else 1
        mat = fitz.Matrix(zoom_x, zoom_y)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)
        doc.close()
        arr = np.frombuffer(pix.samples, dtype=np.uint8)
        arr = arr.reshape(pix.height, pix.width, 3)
        return arr
    except Exception as e:
        return None


def extract_features(img_array: np.ndarray) -> np.ndarray:
    """Extract visual features from a rendered image array."""
    # Ensure correct size
    pil = Image.fromarray(img_array).resize(IMG_SIZE, Image.LANCZOS)
    img = np.array(pil)
    gray = rgb2gray(img)

    # 1. HOG features — shape/structure
    hog_feats = hog(gray, orientations=8, pixels_per_cell=(16, 16),
                    cells_per_block=(2, 2), feature_vector=True)

    # 2. Hu Moments — shape invariants
    m = moments(gray)
    hu = moments_hu(m)
    hu_feats = np.log(np.abs(hu) + 1e-10)

    # 3. LBP — texture pattern
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=64, range=(0, 64), density=True)

    # 4. Color histogram (HSV-like per channel)
    color_hist = np.concatenate([
        np.histogram(img[:, :, c].ravel(), bins=32, range=(0, 256), density=True)[0]
        for c in range(3)
    ])

    # 5. Edge density
    from skimage.filters import sobel
    edges = sobel(gray)
    edge_feats = np.array([edges.mean(), edges.std(), (edges > 0.05).mean()])

    return np.concatenate([hog_feats, hu_feats, lbp_hist, color_hist, edge_feats])


def process_file(xml_path: str):
    """Process a single XML file → (path, features) or None."""
    arr = render_xml_to_array(xml_path)
    if arr is None:
        return None
    feats = extract_features(arr)
    return (xml_path, feats)


def build_features(svg_folder: str, n_workers: int = None):
    """Build feature matrix for all XML files in svg_folder."""
    svg_folder = Path(svg_folder)
    xml_files = sorted(svg_folder.glob("*.xml"))
    
    if not xml_files:
        print(f"❌ No XML files found in {svg_folder}")
        return

    print(f"✅ Found {len(xml_files)} XML files")
    print(f"📐 Image size: {IMG_SIZE}, extracting features...")

    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    all_paths = []
    all_feats = []
    failed = 0

    # Process in batches with multiprocessing
    batch_size = 50
    batches = [xml_files[i:i+batch_size] for i in range(0, len(xml_files), batch_size)]

    for batch in tqdm(batches, desc="Batches"):
        paths_str = [str(p) for p in batch]
        with mp.Pool(processes=min(n_workers, len(paths_str))) as pool:
            results = pool.map(process_file, paths_str)

        for res in results:
            if res is not None:
                all_paths.append(res[0])
                all_feats.append(res[1])
            else:
                failed += 1

    print(f"\n✅ Processed: {len(all_paths)} | ❌ Failed: {failed}")

    features = np.array(all_feats, dtype=np.float32)
    print(f"📊 Feature matrix: {features.shape}")

    # Save
    np.save(FEAT_DIR / "features.npy", features)
    with open(FEAT_DIR / "paths.pkl", "wb") as f:
        pickle.dump(all_paths, f)

    print(f"💾 Saved to {FEAT_DIR}")
    return features, all_paths


if __name__ == "__main__":
    import sys
    folder = sys.argv[1] if len(sys.argv) > 1 else "SVG"
    build_features(folder)