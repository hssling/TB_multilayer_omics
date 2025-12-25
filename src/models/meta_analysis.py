from __future__ import annotations
import math
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.utils.io import ensure_dir
from src.utils.logging import info

def dersimonian_laird(df: pd.DataFrame) -> pd.DataFrame:
    yi = df["d"].astype(float).values
    vi = (df["se"].astype(float).values) ** 2
    wi = 1.0 / vi
    y_fixed = np.sum(wi * yi) / np.sum(wi)
    Q = np.sum(wi * (yi - y_fixed) ** 2)
    k = len(yi)
    c = np.sum(wi) - (np.sum(wi**2) / np.sum(wi))
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    wi_star = 1.0 / (vi + tau2)
    y_re = np.sum(wi_star * yi) / np.sum(wi_star)
    se_re = math.sqrt(1.0 / np.sum(wi_star))
    ci_lo = y_re - 1.96 * se_re
    ci_hi = y_re + 1.96 * se_re
    return pd.DataFrame({"k":[k],"tau2":[tau2],"pooled_d":[y_re],"pooled_se":[se_re],"ci_lo":[ci_lo],"ci_hi":[ci_hi],"Q":[Q]})

def forest_plot(df: pd.DataFrame, pooled_d: float, title: str, out_png: Path):
    df = df.sort_values("d")
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, max(3, len(df)*0.25)))
    ax.errorbar(df["d"], y, xerr=1.96*df["se"], fmt="o")
    ax.axvline(0, linewidth=1)
    ax.axvline(pooled_d, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df["dataset"].astype(str).tolist(), fontsize=8)
    ax.set_xlabel("Effect size (Cohen's d)")
    ax.set_title(title)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def main(effects_csv="reports/tables/curatedTBData_module_effects.csv", reports_dir="reports"):
    effects = pd.read_csv(effects_csv)
    out_tables = ensure_dir(Path(reports_dir)/"tables")
    out_figs = ensure_dir(Path(reports_dir)/"figures")

    summaries = []
    for (contrast, module), g in effects.groupby(["contrast","module"]):
        s = dersimonian_laird(g)
        s["contrast"] = contrast
        s["module"] = module
        summaries.append(s)
        if len(g) >= 5:
            png = out_figs / f"forest_{contrast}_{module}.png"
            forest_plot(g, float(s.iloc[0]["pooled_d"]), f"{module} ({contrast})", png)

    meta = pd.concat(summaries, ignore_index=True)
    meta.to_csv(out_tables/"meta_analysis_modules.csv", index=False)
    info(f"Wrote {out_tables/'meta_analysis_modules.csv'} and forest plots (k>=5).")

if __name__ == "__main__":
    main()
