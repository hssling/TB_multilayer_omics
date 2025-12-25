from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from src.utils.io import ensure_dir, load_yaml
from src.utils.logging import info, warn

def pick_first_existing(cols, candidates):
    cols_l = [c.lower() for c in cols]
    for cand in candidates:
        if cand.lower() in cols_l:
            return cols[cols_l.index(cand.lower())]
    for cand in candidates:
        for c in cols:
            if cand.lower() in c.lower():
                return c
    return None

def coerce_numeric(s):
    return pd.to_numeric(s.astype(str).str.extract(r"([-+]?[0-9]*\.?[0-9]+)")[0], errors="coerce")

def main(config_path="configs/config.yaml", gse_id="GSE19491"):
    cfg = load_yaml(config_path)
    in_csv = Path("data/interim/geo")/gse_id/f"{gse_id}_module_scores.csv"
    if not in_csv.exists():
        raise SystemExit(f"Missing {in_csv}. Run Rscript src/r/run_geo_gsva.R")

    df = pd.read_csv(in_csv)
    module_cols = [c for c in df.columns if c.startswith("TB_")]

    time_col = pick_first_existing(df.columns, cfg["modeling"]["mixedlm"]["time_fields"])
    subj_col = pick_first_existing(df.columns, cfg["modeling"]["mixedlm"]["subject_fields"])

    if time_col is None or subj_col is None:
        warn("Could not auto-detect time or subject columns. MixedLM skipped.")
        return

    df["_time"] = coerce_numeric(df[time_col])
    df["_subj"] = df[subj_col].astype(str)

    out_tables = ensure_dir(Path(cfg["paths"]["reports_dir"])/"tables")
    out_figs = ensure_dir(Path(cfg["paths"]["reports_dir"])/"figures")

    results_rows = []
    for mod in module_cols:
        d = df[["_subj","_time", mod]].dropna()
        if d["_subj"].nunique() < 10 or d.shape[0] < 30:
            continue
        try:
            model = smf.mixedlm(f"{mod} ~ _time", data=d, groups=d["_subj"])
            fit = model.fit(reml=False, method="lbfgs", maxiter=200, disp=False)
            results_rows.append({
                "module": mod, "time_col": time_col, "subject_col": subj_col,
                "beta_time": float(fit.params.get("_time", np.nan)),
                "se_time": float(fit.bse.get("_time", np.nan)),
                "p_time": float(fit.pvalues.get("_time", np.nan)),
                "n": int(d.shape[0]), "subjects": int(d["_subj"].nunique())
            })

            d2 = d.copy()
            d2["time_round"] = d2["_time"].round()
            g = d2.groupby("time_round")[mod].mean().reset_index()
            fig, ax = plt.subplots(figsize=(7,4))
            ax.plot(g["time_round"], g[mod], marker="o")
            ax.set_title(f"{gse_id} {mod} trajectory")
            ax.set_xlabel(time_col); ax.set_ylabel("ssGSEA score")
            fig.tight_layout()
            fig.savefig(out_figs/f"{gse_id}_{mod}_trajectory.png", dpi=200)
            plt.close(fig)
        except Exception as e:
            warn(f"MixedLM failed for {mod}: {e}")

    if results_rows:
        res = pd.DataFrame(results_rows).sort_values("p_time")
        res.to_csv(out_tables/f"{gse_id}_mixedlm_results.csv", index=False)
        info(f"Wrote {out_tables/f'{gse_id}_mixedlm_results.csv'}")
    else:
        warn("No MixedLM results produced.")

if __name__ == "__main__":
    import sys
    cfgp = sys.argv[1] if len(sys.argv)>1 else "configs/config.yaml"
    gse = sys.argv[2] if len(sys.argv)>2 else "GSE19491"
    main(cfgp, gse)
