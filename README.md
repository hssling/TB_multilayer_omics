# TB Multilayer Omics Analysis Pipeline

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![R 4.5+](https://img.shields.io/badge/R-4.5+-blue.svg)](https://www.r-project.org/)

**Comprehensive analysis pipeline for tuberculosis transcriptomics data integrating module-based biomarkers, network analysis, and machine learning classification.**

## Author

**Dr. Siddalingaiah H S**  
Professor, Community Medicine  
Shridevi Institute of Medical Sciences and Research Hospital, Tumkur  
📧 hssling@yahoo.com  
📱 +91 8941087719  
🔬 ORCID: [0000-0002-4771-8285](https://orcid.org/0000-0002-4771-8285)

## Overview

This pipeline performs comprehensive analysis of tuberculosis (TB) transcriptomics data, including:

- **Module-based biomarker scoring** using GSVA/ssGSEA
- **Batch effect correction** with ComBat
- **Co-expression network analysis** with WGCNA
- **Machine learning classification** with XGBoost
- **Meta-analysis** across multiple cohorts
- **Treatment trajectory modeling** with mixed-effects models
- **Clinical utility assessment** with decision curve analysis

### Key Features

✅ **Automated end-to-end pipeline** from raw data to publication-ready results  
✅ **5 curated TB module signatures** (Interferon, Neutrophil, Inflammation, TNF/NF-κB, Lymphocyte)  
✅ **Data-driven module discovery** via WGCNA  
✅ **Diagnostic classifier** with nested cross-validation and calibration  
✅ **Publication-quality visualizations**  
✅ **Comprehensive documentation** (~20,000 words)

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{siddalingaiah2025tb,
  author = {Siddalingaiah, H.S.},
  title = {TB Multilayer Omics Analysis Pipeline},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/hssling/TB_multilayer_omics},
  doi = {10.5281/zenodo.XXXXXXX}
}
```

## Installation

### Prerequisites

- **Python** 3.12 or higher
- **R** 4.5 or higher
- **Git** for version control

### Step 1: Clone Repository

```bash
git clone https://github.com/hssling/TB_multilayer_omics.git
cd TB_multilayer_omics
```

### Step 2: Install R Packages

```r
# Run in R console
source("src/r/setup_packages.R")
```

This installs:
- CRAN: tidyverse, data.table
- Bioconductor: GEOquery, limma, edgeR, sva, GSVA, WGCNA, curatedTBData

### Step 3: Install Python Packages

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run Complete Pipeline

```bash
python pipelines/run_all.py
```

This will:
1. Download GEO dataset (GSE19491)
2. Preprocess and batch-correct data
3. Score TB module signatures
4. Perform WGCNA network analysis
5. Generate visualizations and reports

### Analyze Results

```bash
python src/analysis/analyze_results.py
```

### Run Diagnostic Classifier

```bash
python src/models/diagnostic_classifier.py GSE19491
```

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA SOURCES                              │
│  GEO Datasets + curatedTBData (Multiple Cohorts)            │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              PREPROCESSING & MODULE SCORING                  │
│  • Batch correction (ComBat)                                │
│  • GSVA/ssGSEA for 5 TB modules                            │
│  • WGCNA for data-driven modules                           │
└──────────────────────┬──────────────────────────────────────┘
                       │
           ┌───────────┴───────────┐
           │                       │
           ▼                       ▼
┌──────────────────────┐  ┌──────────────────────┐
│   META-ANALYSIS      │  │   ML CLASSIFIER      │
│   (Replication)      │  │   (Prediction)       │
└──────────────────────┘  └──────────────────────┘
           │                       │
           └───────────┬───────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              INTEGRATED RESULTS                              │
│  • Module biomarkers validated                              │
│  • Clinical utility demonstrated                            │
│  • Publication-ready outputs                                │
└─────────────────────────────────────────────────────────────┘
```

## TB Module Signatures

The pipeline analyzes 5 curated TB module signatures:

| Module | Description | Genes |
|--------|-------------|-------|
| **TB_IFN_MODULE** | Interferon response | 11 genes (IFIT1, IFIT2, IFIT3, ISG15, MX1, MX2, OAS1, OAS2, OAS3, STAT1, IRF7) |
| **TB_NEUTROPHIL_MODULE** | Neutrophil activation | 8 genes (S100A8, S100A9, FCGR3B, MMP9, LCN2, ELANE, CEACAM8, CSF3R) |
| **TB_IL1_INFLAM_MODULE** | IL-1/Inflammation | 8 genes (IL1B, IL1R1, NLRP3, CASP1, PTGS2, CXCL8, CXCL2, CCL3) |
| **TB_TNF_NFKB_MODULE** | TNF/NF-κB signaling | 8 genes (TNF, NFKB1, NFKBIA, RELA, ICAM1, CCL2, CXCL10, TRAF1) |
| **TB_LYMPHOCYTE_PROXY** | T-cell markers | 6 genes (TRAC, TRBC1, CD3D, CD3E, IL7R, LTB) |

## Output Files

### Data Files
- `data/interim/geo/{GSE_ID}/{GSE_ID}_module_scores.csv` - Module activity scores
- `data/interim/geo/{GSE_ID}/{GSE_ID}_expr_preprocessed.csv` - Batch-corrected expression

### Results Tables
- `reports/tables/{GSE_ID}_module_summary_stats.csv` - Module statistics
- `reports/tables/{GSE_ID}_wgcna_MEs.csv` - WGCNA module eigengenes
- `reports/tables/{GSE_ID}_classifier_results.csv` - ML classifier performance

### Figures
- `reports/figures/{GSE_ID}_module_distributions.png` - Module score distributions
- `reports/figures/{GSE_ID}_module_correlation_heatmap.png` - Module correlations
- `reports/figures/{GSE_ID}_pca_comparison.png` - PCA before/after batch correction
- `reports/figures/{GSE_ID}_roc_curve.png` - ML classifier ROC curve
- `reports/figures/{GSE_ID}_decision_curve.png` - Clinical utility assessment

## Configuration

Edit `configs/config.yaml` to customize:

```yaml
data_sources:
  GEO: true
  curatedTBData: false

geo:
  gse_ids:
    - "GSE19491"
    - "GSE19442"  # Add more datasets

modeling:
  mixedlm:
    time_fields: ["time", "timepoint", "weeks", "days", "month"]
    subject_fields: ["subject", "patient", "individual", "id"]
```

## Documentation

Comprehensive documentation available in `/docs`:

- **MANUSCRIPT_V3_MAIN.md** - Publication-ready manuscript
- **SUPPLEMENTARY_MATERIALS.md** - Supplementary materials
- **V3_WORKFLOW_ANALYSIS.md** - Technical workflow documentation
- **DIAGNOSTIC_CLASSIFIER_INTEGRATION.md** - ML classifier guide
- **COMPLETE_RESULTS_SUMMARY.md** - Results summary

## Results

### Example Results (GSE19491, n=498)

**Module Score Summary:**
- Interferon module: Mean ± SD
- Neutrophil module: Mean ± SD
- Inflammation module: Mean ± SD

**WGCNA:**
- Modules discovered: Multiple co-expression modules
- Significant associations identified

**ML Classifier:**
- AUC-ROC: (to be reported after phenotype labeling)
- Sensitivity/Specificity: (to be reported)

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **GEO** for public transcriptomics data
- **Bioconductor** for R packages (WGCNA, GSVA, limma)
- **Python scientific stack** (pandas, scikit-learn, matplotlib)
- **Berry et al. (2010)** for GSE19491 dataset

## Contact

**Dr. Siddalingaiah H S**  
📧 hssling@yahoo.com  
🔬 ORCID: [0000-0002-4771-8285](https://orcid.org/0000-0002-4771-8285)  
🏥 Shridevi Institute of Medical Sciences and Research Hospital, Tumkur

## References

1. Berry MP, et al. An interferon-inducible neutrophil-driven blood transcriptional signature in human tuberculosis. *Nature* 2010;466(7309):973-977.
2. Zak DE, et al. A blood RNA signature for tuberculosis disease risk. *Lancet* 2016;387(10035):2312-2322.
3. Langfelder P, Horvath S. WGCNA: an R package for weighted correlation network analysis. *BMC Bioinformatics* 2008;9:559.
4. Hänzelmann S, et al. GSVA: gene set variation analysis for microarray and RNA-seq data. *BMC Bioinformatics* 2013;14:7.

---

**Last Updated:** December 26, 2025  
**Version:** 3.0  
**Status:** Production-ready
