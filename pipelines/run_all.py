from __future__ import annotations
import subprocess, sys, os
from pathlib import Path

# Add current directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.io import load_yaml
from src.utils.logging import info

# Full path to Rscript
RSCRIPT = r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe"

def run(cmd):
    # Replace "Rscript" with full path
    if cmd[0] == "Rscript":
        cmd[0] = RSCRIPT
    info(" ".join(cmd))
    p = subprocess.run(cmd, check=False, shell=True)
    if p.returncode != 0:
        raise SystemExit(p.returncode)

def main():
    cfg = load_yaml("configs/config.yaml")

    if cfg["data_sources"].get("GEO", True):
        for gse in cfg["geo"]["gse_ids"]:
            run(["Rscript", "src/r/run_geo_download.R", gse])
            run(["Rscript", "src/r/run_geo_preprocess.R", gse])
            run(["Rscript", "src/r/run_geo_gsva.R", gse, "genesets/tb_modules.gmt"])
            run(["Rscript", "src/r/run_geo_wgcna.R", gse])
            run([sys.executable, "src/models/mixed_effects.py", "configs/config.yaml", gse])
            run([sys.executable, "src/qc/plot_pca.py", gse])

    if cfg["data_sources"].get("curatedTBData", True):
        run(["Rscript", "src/r/run_curatedTBData_effects.R"])
        run([sys.executable, "src/models/meta_analysis.py"])

    gse0 = cfg["geo"]["gse_ids"][0] if cfg["geo"]["gse_ids"] else "GSE19491"
    run([sys.executable, "src/reports/render_manuscript.py", gse0])

    info("v3 Pipeline complete. See reports/")

if __name__ == "__main__":
    main()
