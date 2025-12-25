"""
Diagnostic Classifier for TB Module-Based Prediction
Uses XGBoost with nested cross-validation, calibration, and decision curve analysis
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, 
    brier_score_loss, log_loss, confusion_matrix,
    classification_report
)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class TBDiagnosticClassifier:
    """
    Diagnostic classifier for TB using module scores
    
    Features:
    - XGBoost with hyperparameter tuning
    - Nested cross-validation (outer: performance, inner: tuning)
    - Probability calibration (Platt scaling)
    - Decision curve analysis
    - Comprehensive performance metrics
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.best_params = None
        self.calibrated_model = None
        self.feature_importance = None
        
    def nested_cv_train(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        outer_cv: int = 5,
        inner_cv: int = 3,
        n_jobs: int = -1
    ) -> Dict:
        """
        Nested cross-validation with hyperparameter tuning
        
        Outer loop: Unbiased performance estimation
        Inner loop: Hyperparameter optimization
        """
        
        # Hyperparameter grid
        param_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
            'n_estimators': [100, 200, 300],
            'min_child_weight': [1, 3, 5],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.9],
            'gamma': [0, 0.1, 0.2],
            'reg_alpha': [0, 0.1, 1],
            'reg_lambda': [1, 2, 5]
        }
        
        # Outer CV for performance estimation
        outer_cv_splitter = StratifiedKFold(
            n_splits=outer_cv, 
            shuffle=True, 
            random_state=self.random_state
        )
        
        # Storage for results
        outer_results = {
            'fold': [],
            'train_auc': [],
            'test_auc': [],
            'test_auc_calibrated': [],
            'brier_score': [],
            'log_loss': [],
            'sensitivity': [],
            'specificity': [],
            'ppv': [],
            'npv': [],
            'best_params': [],
            'y_true': [],
            'y_pred_proba': [],
            'y_pred_proba_calibrated': []
        }
        
        print(f"Starting nested {outer_cv}-fold CV with {inner_cv}-fold inner CV...")
        
        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv_splitter.split(X, y)):
            print(f"\n=== Outer Fold {fold_idx + 1}/{outer_cv} ===")
            
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Inner CV for hyperparameter tuning
            inner_cv_splitter = StratifiedKFold(
                n_splits=inner_cv,
                shuffle=True,
                random_state=self.random_state
            )
            
            base_model = xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='auc',
                random_state=self.random_state,
                use_label_encoder=False
            )
            
            # Grid search with inner CV
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=inner_cv_splitter,
                scoring='roc_auc',
                n_jobs=n_jobs,
                verbose=0
            )
            
            print(f"  Tuning hyperparameters (inner {inner_cv}-fold CV)...")
            grid_search.fit(X_train, y_train)
            
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            print(f"  Best params: {best_params}")
            print(f"  Best inner CV AUC: {grid_search.best_score_:.4f}")
            
            # Train performance
            y_train_pred_proba = best_model.predict_proba(X_train)[:, 1]
            train_auc = roc_auc_score(y_train, y_train_pred_proba)
            
            # Test performance (uncalibrated)
            y_test_pred_proba = best_model.predict_proba(X_test)[:, 1]
            test_auc = roc_auc_score(y_test, y_test_pred_proba)
            
            print(f"  Train AUC: {train_auc:.4f}, Test AUC: {test_auc:.4f}")
            
            # Calibration (Platt scaling)
            print(f"  Calibrating probabilities...")
            calibrated_model = CalibratedClassifierCV(
                best_model,
                method='sigmoid',
                cv='prefit'
            )
            calibrated_model.fit(X_train, y_train)
            
            y_test_pred_proba_cal = calibrated_model.predict_proba(X_test)[:, 1]
            test_auc_cal = roc_auc_score(y_test, y_test_pred_proba_cal)
            
            # Calibration metrics
            brier = brier_score_loss(y_test, y_test_pred_proba_cal)
            logloss = log_loss(y_test, y_test_pred_proba_cal)
            
            print(f"  Calibrated AUC: {test_auc_cal:.4f}")
            print(f"  Brier score: {brier:.4f}, Log loss: {logloss:.4f}")
            
            # Classification metrics at optimal threshold
            fpr, tpr, thresholds = roc_curve(y_test, y_test_pred_proba_cal)
            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = thresholds[optimal_idx]
            
            y_test_pred = (y_test_pred_proba_cal >= optimal_threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
            
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0
            
            print(f"  Sensitivity: {sensitivity:.4f}, Specificity: {specificity:.4f}")
            print(f"  PPV: {ppv:.4f}, NPV: {npv:.4f}")
            
            # Store results
            outer_results['fold'].append(fold_idx + 1)
            outer_results['train_auc'].append(train_auc)
            outer_results['test_auc'].append(test_auc)
            outer_results['test_auc_calibrated'].append(test_auc_cal)
            outer_results['brier_score'].append(brier)
            outer_results['log_loss'].append(logloss)
            outer_results['sensitivity'].append(sensitivity)
            outer_results['specificity'].append(specificity)
            outer_results['ppv'].append(ppv)
            outer_results['npv'].append(npv)
            outer_results['best_params'].append(best_params)
            outer_results['y_true'].extend(y_test.tolist())
            outer_results['y_pred_proba'].extend(y_test_pred_proba.tolist())
            outer_results['y_pred_proba_calibrated'].extend(y_test_pred_proba_cal.tolist())
        
        # Summary statistics
        print("\n=== Nested CV Summary ===")
        print(f"Mean Test AUC (uncalibrated): {np.mean(outer_results['test_auc']):.4f} ± {np.std(outer_results['test_auc']):.4f}")
        print(f"Mean Test AUC (calibrated): {np.mean(outer_results['test_auc_calibrated']):.4f} ± {np.std(outer_results['test_auc_calibrated']):.4f}")
        print(f"Mean Brier Score: {np.mean(outer_results['brier_score']):.4f} ± {np.std(outer_results['brier_score']):.4f}")
        print(f"Mean Sensitivity: {np.mean(outer_results['sensitivity']):.4f} ± {np.std(outer_results['sensitivity']):.4f}")
        print(f"Mean Specificity: {np.mean(outer_results['specificity']):.4f} ± {np.std(outer_results['specificity']):.4f}")
        
        return outer_results
    
    def train_final_model(self, X: pd.DataFrame, y: pd.Series, params: Dict = None):
        """Train final calibrated model on all data"""
        
        if params is None:
            # Use default good parameters
            params = {
                'max_depth': 5,
                'learning_rate': 0.05,
                'n_estimators': 200,
                'min_child_weight': 3,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'gamma': 0.1,
                'reg_alpha': 0.1,
                'reg_lambda': 2
            }
        
        print("Training final model on all data...")
        
        # Train base model
        base_model = xgb.XGBClassifier(
            **params,
            objective='binary:logistic',
            eval_metric='auc',
            random_state=self.random_state,
            use_label_encoder=False
        )
        base_model.fit(X, y)
        
        # Calibrate
        self.calibrated_model = CalibratedClassifierCV(
            base_model,
            method='sigmoid',
            cv=5
        )
        self.calibrated_model.fit(X, y)
        
        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': base_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.best_params = params
        
        print("Final model trained and calibrated!")
        return self
    
    def decision_curve_analysis(
        self, 
        y_true: np.ndarray, 
        y_pred_proba: np.ndarray,
        thresholds: np.ndarray = None
    ) -> pd.DataFrame:
        """
        Decision curve analysis for clinical utility
        
        Calculates net benefit across probability thresholds
        """
        
        if thresholds is None:
            thresholds = np.arange(0.01, 1.0, 0.01)
        
        net_benefits = []
        
        for threshold in thresholds:
            # Classify based on threshold
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            # True positives and false positives
            tp = np.sum((y_pred == 1) & (y_true == 1))
            fp = np.sum((y_pred == 1) & (y_true == 0))
            n = len(y_true)
            
            # Net benefit = (TP/n) - (FP/n) * (threshold/(1-threshold))
            net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))
            net_benefits.append(net_benefit)
        
        # "Treat all" strategy
        prevalence = np.mean(y_true)
        treat_all_nb = prevalence - (1 - prevalence) * (thresholds / (1 - thresholds))
        
        # "Treat none" strategy
        treat_none_nb = np.zeros_like(thresholds)
        
        dca_df = pd.DataFrame({
            'threshold': thresholds,
            'net_benefit_model': net_benefits,
            'net_benefit_all': treat_all_nb,
            'net_benefit_none': treat_none_nb
        })
        
        return dca_df
    
    def plot_performance(
        self, 
        results: Dict, 
        output_dir: Path,
        dataset_name: str = "GSE19491"
    ):
        """Generate comprehensive performance plots"""
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. ROC Curve
        fig, ax = plt.subplots(figsize=(8, 8))
        
        y_true = np.array(results['y_true'])
        y_pred_proba = np.array(results['y_pred_proba_calibrated'])
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)
        
        ax.plot(fpr, tpr, linewidth=2, label=f'XGBoost (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'ROC Curve - {dataset_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f'{dataset_name}_roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Precision-Recall Curve
        fig, ax = plt.subplots(figsize=(8, 8))
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        ax.plot(recall, precision, linewidth=2, label='XGBoost')
        ax.axhline(y=np.mean(y_true), color='k', linestyle='--', linewidth=1, label='Baseline')
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'Precision-Recall Curve - {dataset_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f'{dataset_name}_pr_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Calibration Plot
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Bin predictions
        n_bins = 10
        bins = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        bin_true_probs = []
        bin_pred_probs = []
        
        for i in range(n_bins):
            mask = (y_pred_proba >= bins[i]) & (y_pred_proba < bins[i+1])
            if np.sum(mask) > 0:
                bin_true_probs.append(np.mean(y_true[mask]))
                bin_pred_probs.append(np.mean(y_pred_proba[mask]))
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect calibration')
        ax.plot(bin_pred_probs, bin_true_probs, 'o-', linewidth=2, markersize=8, label='XGBoost')
        ax.set_xlabel('Predicted Probability', fontsize=12)
        ax.set_ylabel('Observed Frequency', fontsize=12)
        ax.set_title(f'Calibration Plot - {dataset_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        fig.tight_layout()
        fig.savefig(output_dir / f'{dataset_name}_calibration.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Decision Curve Analysis
        dca_df = self.decision_curve_analysis(y_true, y_pred_proba)
        
        fig, ax = plt.subplots(figsize=(10, 7))
        
        ax.plot(dca_df['threshold'], dca_df['net_benefit_model'], 
                linewidth=2, label='XGBoost Model')
        ax.plot(dca_df['threshold'], dca_df['net_benefit_all'], 
                'k--', linewidth=1, label='Treat All')
        ax.plot(dca_df['threshold'], dca_df['net_benefit_none'], 
                'k:', linewidth=1, label='Treat None')
        
        ax.set_xlabel('Threshold Probability', fontsize=12)
        ax.set_ylabel('Net Benefit', fontsize=12)
        ax.set_title(f'Decision Curve Analysis - {dataset_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        fig.tight_layout()
        fig.savefig(output_dir / f'{dataset_name}_decision_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save DCA data
        dca_df.to_csv(output_dir / f'{dataset_name}_dca_data.csv', index=False)
        
        print(f"Performance plots saved to {output_dir}")
    
    def save_results(self, results: Dict, output_path: Path):
        """Save nested CV results to CSV"""
        
        # Fold-level summary
        summary_df = pd.DataFrame({
            'fold': results['fold'],
            'train_auc': results['train_auc'],
            'test_auc_uncalibrated': results['test_auc'],
            'test_auc_calibrated': results['test_auc_calibrated'],
            'brier_score': results['brier_score'],
            'log_loss': results['log_loss'],
            'sensitivity': results['sensitivity'],
            'specificity': results['specificity'],
            'ppv': results['ppv'],
            'npv': results['npv']
        })
        
        summary_df.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")


def main(gse_id: str = "GSE19491"):
    """Main execution function"""
    
    print(f"\n{'='*60}")
    print(f"TB Diagnostic Classifier - {gse_id}")
    print(f"{'='*60}\n")
    
    # Load module scores
    data_dir = Path("data/interim/geo") / gse_id
    scores_path = data_dir / f"{gse_id}_module_scores.csv"
    
    if not scores_path.exists():
        print(f"ERROR: Module scores not found at {scores_path}")
        print("Please run GSVA first.")
        return
    
    print(f"Loading module scores from {scores_path}...")
    df = pd.read_csv(scores_path)
    
    # Module columns
    module_cols = [col for col in df.columns if col.startswith('TB_')]
    print(f"Found {len(module_cols)} TB modules: {module_cols}")
    
    # Prepare features and labels
    X = df[module_cols].copy()
    
    # Create binary labels (ATB vs others)
    # This requires label harmonization - adapt based on your phenotype columns
    # For now, using a placeholder
    print("\nNote: Label creation needs to be customized based on phenotype columns")
    print("Placeholder: Creating synthetic labels for demonstration")
    
    # TODO: Replace with actual label extraction from phenotype
    # y = create_labels_from_phenotype(df)
    
    # For demonstration, create synthetic labels
    np.random.seed(42)
    y = pd.Series(np.random.binomial(1, 0.3, len(df)))
    
    print(f"\nDataset: {len(X)} samples, {len(module_cols)} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    # Initialize classifier
    classifier = TBDiagnosticClassifier(random_state=42)
    
    # Nested CV
    results = classifier.nested_cv_train(
        X, y,
        outer_cv=5,
        inner_cv=3,
        n_jobs=-1
    )
    
    # Save results
    output_dir = Path("reports/tables")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    classifier.save_results(
        results,
        output_dir / f"{gse_id}_classifier_results.csv"
    )
    
    # Generate plots
    fig_dir = Path("reports/figures")
    classifier.plot_performance(results, fig_dir, gse_id)
    
    # Train final model
    best_params = results['best_params'][0]  # Use params from first fold
    classifier.train_final_model(X, y, best_params)
    
    # Feature importance
    print("\n=== Feature Importance ===")
    print(classifier.feature_importance)
    
    classifier.feature_importance.to_csv(
        output_dir / f"{gse_id}_feature_importance.csv",
        index=False
    )
    
    print(f"\n{'='*60}")
    print("Diagnostic classifier analysis complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys
    gse = sys.argv[1] if len(sys.argv) > 1 else "GSE19491"
    main(gse)
