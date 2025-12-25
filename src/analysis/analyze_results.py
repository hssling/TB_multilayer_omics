"""
Comprehensive Analysis of TB Multilayer Omics Results
Analyzes module scores, WGCNA results, and creates publication-quality visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.cluster import hierarchy
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'

class TBResultsAnalyzer:
    """Comprehensive analysis of TB multilayer omics results"""
    
    def __init__(self, gse_id="GSE19491"):
        self.gse_id = gse_id
        self.data_dir = Path("data/interim/geo") / gse_id
        self.results_dir = Path("reports/tables")
        self.figures_dir = Path("reports/figures")
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        print(f"Loading data for {gse_id}...")
        self.load_data()
        
    def load_data(self):
        """Load all result files"""
        
        # Module scores
        module_scores_path = self.data_dir / f"{self.gse_id}_module_scores.csv"
        if module_scores_path.exists():
            self.module_scores = pd.read_csv(module_scores_path)
            print(f"✅ Loaded module scores: {self.module_scores.shape}")
        else:
            print(f"❌ Module scores not found at {module_scores_path}")
            self.module_scores = None
        
        # WGCNA module eigengenes
        wgcna_mes_path = self.results_dir / f"{self.gse_id}_wgcna_MEs.csv"
        if wgcna_mes_path.exists():
            self.wgcna_mes = pd.read_csv(wgcna_mes_path)
            print(f"✅ Loaded WGCNA MEs: {self.wgcna_mes.shape}")
        else:
            print(f"❌ WGCNA MEs not found")
            self.wgcna_mes = None
        
        # WGCNA associations
        wgcna_assoc_path = self.results_dir / f"{self.gse_id}_wgcna_assoc.csv"
        if wgcna_assoc_path.exists():
            self.wgcna_assoc = pd.read_csv(wgcna_assoc_path)
            print(f"✅ Loaded WGCNA associations: {self.wgcna_assoc.shape}")
        else:
            print(f"❌ WGCNA associations not found")
            self.wgcna_assoc = None
        
        # PCA data
        pca_before_path = self.results_dir / f"{self.gse_id}_pca_before.csv"
        pca_after_path = self.results_dir / f"{self.gse_id}_pca_after.csv"
        
        if pca_before_path.exists():
            self.pca_before = pd.read_csv(pca_before_path)
            print(f"✅ Loaded PCA before: {self.pca_before.shape}")
        else:
            self.pca_before = None
            
        if pca_after_path.exists():
            self.pca_after = pd.read_csv(pca_after_path)
            print(f"✅ Loaded PCA after: {self.pca_after.shape}")
        else:
            self.pca_after = None
    
    def analyze_module_scores(self):
        """Comprehensive analysis of TB module scores"""
        
        if self.module_scores is None:
            print("No module scores to analyze")
            return
        
        print("\n" + "="*60)
        print("TB MODULE SCORES ANALYSIS")
        print("="*60)
        
        # Identify module columns
        module_cols = [col for col in self.module_scores.columns if col.startswith('TB_')]
        
        print(f"\nFound {len(module_cols)} TB modules:")
        for col in module_cols:
            print(f"  - {col}")
        
        # Summary statistics
        print("\n--- Module Score Summary Statistics ---")
        summary = self.module_scores[module_cols].describe()
        print(summary)
        
        # Save summary
        summary.to_csv(self.results_dir / f"{self.gse_id}_module_summary_stats.csv")
        
        # Correlation between modules
        print("\n--- Module Correlations ---")
        module_corr = self.module_scores[module_cols].corr()
        print(module_corr)
        
        # Save correlation matrix
        module_corr.to_csv(self.results_dir / f"{self.gse_id}_module_correlations.csv")
        
        # Visualizations
        self.plot_module_distributions(module_cols)
        self.plot_module_correlations(module_cols)
        self.plot_module_heatmap(module_cols)
        
        return module_cols
    
    def plot_module_distributions(self, module_cols):
        """Plot distribution of module scores"""
        
        n_modules = len(module_cols)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(module_cols):
            if idx < len(axes):
                ax = axes[idx]
                
                # Simple histogram
                self.module_scores[col].hist(bins=30, ax=ax, alpha=0.7, 
                                            edgecolor='black', color='steelblue')
                
                # Add mean line
                mean_val = self.module_scores[col].mean()
                ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                          label=f'Mean: {mean_val:.2f}')
                
                ax.set_xlabel('Module Score', fontsize=10)
                ax.set_ylabel('Frequency', fontsize=10)
                ax.set_title(col.replace('TB_', '').replace('_', ' '), 
                           fontsize=11, fontweight='bold')
                ax.legend(fontsize=9)
                ax.grid(alpha=0.3)
        
        # Remove extra subplots
        for idx in range(len(module_cols), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{self.gse_id}_module_distributions.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved module distributions plot")
    
    def plot_module_correlations(self, module_cols):
        """Plot correlation heatmap between modules"""
        
        corr_matrix = self.module_scores[module_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   ax=ax, vmin=-1, vmax=1)
        
        # Clean labels
        labels = [col.replace('TB_', '').replace('_', '\n') for col in module_cols]
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels, rotation=0)
        
        ax.set_title(f'TB Module Correlation Matrix\n{self.gse_id} (n={len(self.module_scores)})', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{self.gse_id}_module_correlation_heatmap.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved module correlation heatmap")
    
    def plot_module_heatmap(self, module_cols):
        """Plot clustered heatmap of module scores across samples"""
        
        # Sample subset if too many samples
        if len(self.module_scores) > 100:
            sample_indices = np.random.choice(len(self.module_scores), 100, replace=False)
            data = self.module_scores.iloc[sample_indices][module_cols]
        else:
            data = self.module_scores[module_cols]
        
        # Z-score normalization
        data_norm = (data - data.mean()) / data.std()
        
        # Hierarchical clustering
        fig, ax = plt.subplots(figsize=(10, 12))
        
        sns.clustermap(data_norm.T, cmap='RdBu_r', center=0, 
                      figsize=(12, 8), dendrogram_ratio=0.15,
                      cbar_kws={'label': 'Z-score'},
                      yticklabels=[col.replace('TB_', '').replace('_', ' ') for col in module_cols],
                      xticklabels=False)
        
        plt.suptitle(f'TB Module Activity Heatmap\n{self.gse_id}', 
                    fontsize=14, fontweight='bold', y=0.98)
        
        plt.savefig(self.figures_dir / f"{self.gse_id}_module_heatmap_clustered.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved clustered module heatmap")
    
    def analyze_wgcna_results(self):
        """Analyze WGCNA module eigengenes and associations"""
        
        if self.wgcna_mes is None:
            print("\nNo WGCNA results to analyze")
            return
        
        print("\n" + "="*60)
        print("WGCNA RESULTS ANALYSIS")
        print("="*60)
        
        # Identify ME columns
        me_cols = [col for col in self.wgcna_mes.columns if col.startswith('ME')]
        
        print(f"\nFound {len(me_cols)} WGCNA modules:")
        for col in me_cols:
            print(f"  - {col}")
        
        # Summary statistics
        print("\n--- WGCNA Module Summary ---")
        summary = self.wgcna_mes[me_cols].describe()
        print(summary)
        
        # Correlation between WGCNA modules
        me_corr = self.wgcna_mes[me_cols].corr()
        
        # Plot WGCNA module correlations
        self.plot_wgcna_correlations(me_cols, me_corr)
        
        # Analyze associations
        if self.wgcna_assoc is not None:
            self.analyze_wgcna_associations()
    
    def plot_wgcna_correlations(self, me_cols, me_corr):
        """Plot WGCNA module correlation heatmap"""
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(me_corr, annot=False, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   ax=ax, vmin=-1, vmax=1)
        
        ax.set_title(f'WGCNA Module Correlation Matrix\n{self.gse_id} ({len(me_cols)} modules)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{self.gse_id}_wgcna_module_correlations.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved WGCNA module correlation heatmap")
    
    def analyze_wgcna_associations(self):
        """Analyze WGCNA module-phenotype associations"""
        
        print("\n--- WGCNA Module-Phenotype Associations ---")
        
        # Filter significant associations (|r| > 0.3)
        sig_assoc = self.wgcna_assoc[abs(self.wgcna_assoc['cor']) > 0.3].copy()
        
        if len(sig_assoc) > 0:
            print(f"\nFound {len(sig_assoc)} significant associations (|r| > 0.3):")
            print(sig_assoc.sort_values('cor', key=abs, ascending=False))
            
            # Save significant associations
            sig_assoc.to_csv(self.results_dir / f"{self.gse_id}_wgcna_significant_assoc.csv", 
                           index=False)
            
            # Plot top associations
            self.plot_top_associations(sig_assoc)
        else:
            print("No significant associations found (|r| > 0.3)")
    
    def plot_top_associations(self, sig_assoc):
        """Plot top WGCNA module-phenotype associations"""
        
        # Get top 20 associations by absolute correlation
        top_assoc = sig_assoc.nlargest(min(20, len(sig_assoc)), 'cor', key=abs)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create barplot
        colors = ['red' if x < 0 else 'blue' for x in top_assoc['cor']]
        y_pos = np.arange(len(top_assoc))
        
        ax.barh(y_pos, top_assoc['cor'], color=colors, alpha=0.7, edgecolor='black')
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{row['module']} - {row['feature']}" 
                           for _, row in top_assoc.iterrows()], fontsize=8)
        ax.set_xlabel('Correlation Coefficient', fontsize=11)
        ax.set_title(f'Top WGCNA Module-Phenotype Associations\n{self.gse_id}', 
                    fontsize=13, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{self.gse_id}_wgcna_top_associations.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved WGCNA top associations plot")
    
    def plot_pca_comparison(self):
        """Plot PCA before and after batch correction"""
        
        if self.pca_before is None or self.pca_after is None:
            print("\nPCA data not available")
            return
        
        print("\n" + "="*60)
        print("PCA ANALYSIS")
        print("="*60)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # PCA before batch correction
        ax1.scatter(self.pca_before['PC1'], self.pca_before['PC2'], 
                   alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        ax1.set_xlabel('PC1', fontsize=12)
        ax1.set_ylabel('PC2', fontsize=12)
        ax1.set_title('Before Batch Correction', fontsize=13, fontweight='bold')
        ax1.grid(alpha=0.3)
        
        # PCA after batch correction
        ax2.scatter(self.pca_after['PC1'], self.pca_after['PC2'], 
                   alpha=0.6, s=50, edgecolors='black', linewidth=0.5, color='green')
        ax2.set_xlabel('PC1', fontsize=12)
        ax2.set_ylabel('PC2', fontsize=12)
        ax2.set_title('After Batch Correction (ComBat)', fontsize=13, fontweight='bold')
        ax2.grid(alpha=0.3)
        
        plt.suptitle(f'PCA Comparison - {self.gse_id} (n={len(self.pca_before)})', 
                    fontsize=15, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        plt.savefig(self.figures_dir / f"{self.gse_id}_pca_comparison.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved PCA comparison plot")
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        
        report_path = self.results_dir / f"{self.gse_id}_ANALYSIS_SUMMARY.txt"
        
        with open(report_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write(f"TB MULTILAYER OMICS ANALYSIS SUMMARY - {self.gse_id}\n")
            f.write("="*70 + "\n\n")
            
            # Dataset info
            if self.module_scores is not None:
                f.write(f"Dataset: {self.gse_id}\n")
                f.write(f"Samples: {len(self.module_scores)}\n\n")
            
            # Module scores
            if self.module_scores is not None:
                module_cols = [col for col in self.module_scores.columns if col.startswith('TB_')]
                f.write(f"TB Modules Analyzed: {len(module_cols)}\n")
                for col in module_cols:
                    f.write(f"  - {col}\n")
                f.write("\n")
                
                f.write("Module Score Summary:\n")
                f.write(self.module_scores[module_cols].describe().to_string())
                f.write("\n\n")
            
            # WGCNA results
            if self.wgcna_mes is not None:
                me_cols = [col for col in self.wgcna_mes.columns if col.startswith('ME')]
                f.write(f"WGCNA Modules Discovered: {len(me_cols)}\n")
                f.write(f"Module Colors: {', '.join([col.replace('ME', '') for col in me_cols])}\n\n")
            
            # Associations
            if self.wgcna_assoc is not None:
                sig_assoc = self.wgcna_assoc[abs(self.wgcna_assoc['cor']) > 0.3]
                f.write(f"Significant Module-Phenotype Associations (|r| > 0.3): {len(sig_assoc)}\n\n")
                
                if len(sig_assoc) > 0:
                    f.write("Top 10 Associations:\n")
                    top10 = sig_assoc.nlargest(10, 'cor', key=abs)
                    f.write(top10.to_string(index=False))
                    f.write("\n\n")
            
            # Files generated
            f.write("="*70 + "\n")
            f.write("FILES GENERATED\n")
            f.write("="*70 + "\n\n")
            
            f.write("Data Files:\n")
            f.write(f"  - {self.gse_id}_module_scores.csv\n")
            f.write(f"  - {self.gse_id}_wgcna_MEs.csv\n")
            f.write(f"  - {self.gse_id}_wgcna_assoc.csv\n\n")
            
            f.write("Analysis Files:\n")
            f.write(f"  - {self.gse_id}_module_summary_stats.csv\n")
            f.write(f"  - {self.gse_id}_module_correlations.csv\n")
            f.write(f"  - {self.gse_id}_wgcna_significant_assoc.csv\n\n")
            
            f.write("Figures:\n")
            f.write(f"  - {self.gse_id}_module_distributions.png\n")
            f.write(f"  - {self.gse_id}_module_correlation_heatmap.png\n")
            f.write(f"  - {self.gse_id}_module_heatmap_clustered.png\n")
            f.write(f"  - {self.gse_id}_wgcna_module_correlations.png\n")
            f.write(f"  - {self.gse_id}_wgcna_top_associations.png\n")
            f.write(f"  - {self.gse_id}_pca_comparison.png\n\n")
        
        print(f"\n✅ Saved comprehensive summary report: {report_path}")


def main():
    """Main analysis function"""
    
    print("\n" + "="*70)
    print("TB MULTILAYER OMICS - COMPREHENSIVE RESULTS ANALYSIS")
    print("="*70 + "\n")
    
    # Initialize analyzer
    analyzer = TBResultsAnalyzer(gse_id="GSE19491")
    
    # Analyze module scores
    analyzer.analyze_module_scores()
    
    # Analyze WGCNA results
    analyzer.analyze_wgcna_results()
    
    # Plot PCA comparison
    analyzer.plot_pca_comparison()
    
    # Generate summary report
    analyzer.generate_summary_report()
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nAll results saved to:")
    print(f"  - Tables: reports/tables/")
    print(f"  - Figures: reports/figures/")
    print("\n")


if __name__ == "__main__":
    main()
