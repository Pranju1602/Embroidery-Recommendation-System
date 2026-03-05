"""
One-shot setup: extract features from all XML files, then build PCA index.
Usage: python setup.py SVG
"""

import sys
import time
from pathlib import Path

def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "SVG"
    
    if not Path(folder).exists():
        print(f"❌ Folder '{folder}' not found!")
        print(f"   Make sure your XML files are in: {Path(folder).absolute()}")
        sys.exit(1)

    print("=" * 55)
    print("  🧵 Embroidery Similarity System — Setup")
    print("=" * 55)

    # Step 1: Extract features
    print("\n📦 STEP 1: Extracting features from XML files...")
    t0 = time.time()
    from src.features import build_features
    result = build_features(folder)
    if result is None:
        print("❌ Feature extraction failed!")
        sys.exit(1)
    t1 = time.time()
    print(f"⏱️  Done in {t1-t0:.1f}s")

    # Step 2: Build PCA index
    print("\n🔬 STEP 2: Building PCA similarity index...")
    from src.index import build_index
    build_index(n_components=64)
    t2 = time.time()
    print(f"⏱️  Done in {t2-t1:.1f}s")

    print("\n" + "=" * 55)
    print("  ✅ Setup complete!")
    print("=" * 55)
    print("\n🚀 Now launch the app:")
    print("   streamlit run app.py")
    print()

if __name__ == "__main__":
    main()