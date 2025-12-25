from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from src.utils.io import ensure_dir
from src.utils.logging import info, warn

def plot(csv_path: Path, out_png: Path, title: str):
    df = pd.read_csv(csv_path)
    if not {"PC1","PC2"}.issubset(df.columns):
        warn(f"Unexpected columns in {csv_path.name}")
        return
    fig, ax = plt.subplots(figsize=(6,5))
    ax.scatter(df["PC1"], df["PC2"], s=10)
    ax.set_title(title)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def main(gse_id="GSE19491", reports_dir="reports"):
    tables = Path(reports_dir)/"tables"
    figs = ensure_dir(Path(reports_dir)/"figures")
    before = tables/f"{gse_id}_pca_before.csv"
    after = tables/f"{gse_id}_pca_after.csv"
    if before.exists():
        plot(before, figs/f"{gse_id}_PCA_before.png", f"{gse_id} PCA before batch correction")
    else:
        warn(f"Missing {before}")
    if after.exists():
        plot(after, figs/f"{gse_id}_PCA_after.png", f"{gse_id} PCA after batch correction")
    else:
        warn(f"Missing {after}")
    info("PCA QC plots done.")

if __name__ == "__main__":
    import sys
    gse = sys.argv[1] if len(sys.argv)>1 else "GSE19491"
    main(gse)
