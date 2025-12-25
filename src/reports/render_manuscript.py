from __future__ import annotations
from pathlib import Path
import pandas as pd
from jinja2 import Template
from src.utils.io import ensure_dir

TEMPLATE = """# Title
**Public-data TB transcriptomics v3: diagnostic module effects and treatment-trajectory dynamics**

## Abstract
**Background:** Host transcriptional programs are associated with active TB and change with treatment.  
**Methods:** Public transcriptomic datasets from GEO and curatedTBData were analyzed. Expression was log-transformed and batch-corrected when batch covariates existed (ComBat). Module activity was scored via ssGSEA/GSVA using an editable GMT file. Diagnostic contrasts (ATB vs LTBI; ATB vs HC) were pooled via random-effects meta-analysis. Longitudinal changes were tested using mixed-effects models. WGCNA provided data-driven modules.  
**Results:** See pooled effect sizes and longitudinal slopes below.  
**Conclusions:** Public data supports reproducible signals for both diagnosis and treatment response.

## Results

## A) Diagnostic story: cross-cohort meta-analysis
{{ meta_table }}

## B) Treatment-trajectory story: mixed-effects ({{ gse_id }})
{{ mixedlm_table }}

## C) Data-driven modules: WGCNA associations ({{ gse_id }})
{{ wgcna_table }}

## Auto figure captions
- Figure 1: PCA QC before/after batch correction for {{ gse_id }}.
- Figure 2: Forest plots for modules (k≥5) from meta-analysis.
- Figure 3: Longitudinal module trajectories from mixed-effects modeling.
"""


def df_to_md(df: pd.DataFrame, cols=None, head=40) -> str:
    if df is None or df.empty:
        return "_(Not available)_"
    if cols:
        df = df[[c for c in cols if c in df.columns]].copy()
    if len(df) > head:
        df = df.head(head)
    return df.to_markdown(index=False)

def main(gse_id="GSE19491", reports_dir="reports"):
    tdir = Path(reports_dir)/"tables"
    meta = pd.read_csv(tdir/"meta_analysis_modules.csv") if (tdir/"meta_analysis_modules.csv").exists() else pd.DataFrame()
    mix = pd.read_csv(tdir/f"{gse_id}_mixedlm_results.csv") if (tdir/f"{gse_id}_mixedlm_results.csv").exists() else pd.DataFrame()
    wg = pd.read_csv(tdir/f"{gse_id}_wgcna_assoc.csv") if (tdir/f"{gse_id}_wgcna_assoc.csv").exists() else pd.DataFrame()

    meta_show = meta.sort_values(["contrast","module"]).copy()
    meta_show = meta_show[["contrast","module","k","pooled_d","ci_lo","ci_hi","tau2"]].head(60) if not meta_show.empty else meta_show
    mix_show = mix.sort_values("p_time").copy()
    mix_show = mix_show[["module","beta_time","se_time","p_time","n","subjects"]].head(25) if not mix_show.empty else mix_show
    wg_show = wg.sort_values("cor", ascending=False).head(25) if not wg.empty else wg

    md = Template(TEMPLATE).render(
        gse_id=gse_id,
        meta_table=df_to_md(meta_show, head=60),
        mixedlm_table=df_to_md(mix_show, head=25),
        wgcna_table=df_to_md(wg_show, head=25)
    )
    out = ensure_dir(Path(reports_dir)/"manuscript")
    (out/"manuscript_autofilled.md").write_text(md, encoding="utf-8")

if __name__ == "__main__":
    import sys
    gse = sys.argv[1] if len(sys.argv)>1 else "GSE19491"
    main(gse)
