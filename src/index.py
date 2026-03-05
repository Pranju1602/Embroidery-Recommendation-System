"""
Build PCA index and perform similarity search for embroidery designs.
"""

import pickle
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

OUTPUTS  = Path("outputs")
FEAT_DIR = OUTPUTS / "features"
IDX_DIR  = OUTPUTS / "index"
IDX_DIR.mkdir(parents=True, exist_ok=True)


def build_index(n_components: int = 64):
    """Load features, apply PCA, save index."""
    features_path = FEAT_DIR / "features.npy"
    paths_path    = FEAT_DIR / "paths.pkl"

    if not features_path.exists():
        print("❌ features.npy not found! Run features.py first.")
        return

    features = np.load(features_path)
    with open(paths_path, "rb") as f:
        paths = pickle.load(f)

    print(f"📊 Features loaded: {features.shape}")

    # Normalize before PCA
    features = normalize(features, norm="l2")

    # PCA — with 516 files, keep n_components sensible
    n_components = min(n_components, len(paths) - 1, features.shape[1])
    print(f"🔬 Applying PCA: {features.shape[1]} → {n_components} dims")
    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(features)
    reduced = normalize(reduced, norm="l2")  # normalize after PCA too

    explained = pca.explained_variance_ratio_.sum()
    print(f"✅ Variance explained: {explained:.1%}")

    # Save
    np.save(IDX_DIR / "reduced_features.npy", reduced.astype(np.float32))
    with open(IDX_DIR / "paths.pkl", "wb") as f:
        pickle.dump(paths, f)
    with open(IDX_DIR / "pca.pkl", "wb") as f:
        pickle.dump(pca, f)

    print(f"💾 Index saved to {IDX_DIR}")
    return pca, reduced, paths


def search(query_features: np.ndarray, top_k: int = 10):
    """Search for similar designs given a query feature vector."""
    reduced  = np.load(IDX_DIR / "reduced_features.npy")
    with open(IDX_DIR / "paths.pkl", "rb") as f:
        paths = pickle.load(f)
    with open(IDX_DIR / "pca.pkl", "rb") as f:
        pca = pickle.load(f)

    # Project query
    q = normalize(query_features.reshape(1, -1), norm="l2")
    q_reduced = pca.transform(q)
    q_reduced = normalize(q_reduced, norm="l2")

    # Cosine similarity (dot product of normalized vectors)
    sims = reduced @ q_reduced.T  # (N, 1)
    sims = sims.flatten()

    top_idx = np.argsort(sims)[::-1][:top_k]
    results = [(paths[i], float(sims[i])) for i in top_idx]
    return results


if __name__ == "__main__":
    build_index()