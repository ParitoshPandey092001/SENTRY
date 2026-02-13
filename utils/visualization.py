import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set publication style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

class MetricsAnalyzer:
    """Clean metrics analysis for research papers"""
    
    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.experiments = []
        self.metrics_df = None
        self.colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A4C93', '#06D6A0']
        
    def load_experiments(self, experiment_names: list) -> None:
        """Load test_results.json from experiment folders"""
        for exp_name in experiment_names:
            json_path = self.base_path / exp_name / "logs" / "test_results.json"
            
            if json_path.exists():
                with open(json_path, 'r') as f:
                    metrics = json.load(f)
                    metrics['experiment'] = exp_name
                    self.experiments.append(metrics)
                    print(f"✓ Loaded: {exp_name}")
            else:
                print(f"✗ Not found: {json_path}")
        
        self._create_dataframe()
    
    def _create_dataframe(self) -> None:
        """Convert to DataFrame"""
        if not self.experiments:
            return
        
        rows = []
        for exp in self.experiments:
            rows.append({
                'Experiment': exp['experiment'],
                'Accuracy': exp['accuracy'],
                'Macro_Precision': exp.get('macro_precision'),
                'Macro_Recall': exp.get('macro_recall'),
                'Macro_F1': exp.get('macro_f1'),
                'Weighted_F1': exp.get('weighted_f1'),
                'Hate_Precision': exp.get('hate_precision'),
                'Hate_Recall': exp.get('hate_recall'),
                'Hate_F1': exp.get('hate_f1'),
                'Hate_Support': exp.get('hate_support'),
                'Offensive_Precision': exp.get('offensive_precision'),
                'Offensive_Recall': exp.get('offensive_recall'),
                'Offensive_F1': exp.get('offensive_f1'),
                'Offensive_Support': exp.get('offensive_support'),
                'Neutral_Precision': exp.get('neutral_precision'),
                'Neutral_Recall': exp.get('neutral_recall'),
                'Neutral_F1': exp.get('neutral_f1'),
                'Neutral_Support': exp.get('neutral_support'),
            })
        
        self.metrics_df = pd.DataFrame(rows)
    
    def create_figure_1(self, save_path: str = "figure1_metrics.png"):
        """Figure 1: Overall performance comparison"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Panel A: Line plot for key metrics
        ax1 = axes[0]
        x = np.arange(len(self.metrics_df))
        
        metrics = ['Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'Weighted_F1']
        labels = ['Accuracy', 'Precision', 'Recall', 'Macro F1', 'Weighted F1']
        
        for metric, label in zip(metrics, labels):
            values = self.metrics_df[metric].values
            ax1.plot(x, values, marker='o', linewidth=2.5, markersize=8, label=label)
        
        ax1.set_xlabel('Experiment', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Score', fontsize=11, fontweight='bold')
        ax1.set_title('(a) Overall Performance Metrics', fontsize=12, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(self.metrics_df['Experiment'], rotation=45, ha='right')
        ax1.legend(frameon=True, loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0.6, 1.0])
        
        # Panel B: Per-class F1 scores
        ax2 = axes[1]
        
        for cls, color in zip(['Hate', 'Offensive', 'Neutral'], 
                              ['#e63946', '#f77f00', '#06d6a0']):
            values = self.metrics_df[f'{cls}_F1'].values
            ax2.plot(x, values, marker='o', linewidth=2.5, markersize=8, 
                    label=cls, color=color)
        
        ax2.set_xlabel('Experiment', fontsize=11, fontweight='bold')
        ax2.set_ylabel('F1 Score', fontsize=11, fontweight='bold')
        ax2.set_title('(b) Per-Class F1 Scores', fontsize=12, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(self.metrics_df['Experiment'], rotation=45, ha='right')
        ax2.legend(frameon=True, loc='best')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.0])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def create_figure_2(self, save_path: str = "figure2_confusion.png"):
        """Figure 2: Confusion matrices"""
        n = len(self.experiments)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if n == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if n > 1 else [axes]
        
        class_names = ['Hate', 'Offensive', 'Neutral']
        
        for idx, (exp, ax) in enumerate(zip(self.experiments, axes)):
            cm = np.array(exp['confusion_matrix'])
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(cm_norm, annot=cm, fmt='d', cmap='Blues',
                       xticklabels=class_names, yticklabels=class_names,
                       ax=ax, cbar=True, square=True, vmin=0, vmax=1)
            
            ax.set_title(f"{exp['experiment']}\nAcc: {exp['accuracy']:.4f}", 
                        fontsize=11, fontweight='bold')
            ax.set_ylabel('True Label', fontsize=10)
            ax.set_xlabel('Predicted Label', fontsize=10)
        
        # Hide extra subplots
        for idx in range(len(self.experiments), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def create_figure_3(self, save_path: str = "figure3_analysis.png"):
        """Figure 3: Precision-Recall and Class Distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Panel A: Precision-Recall curves per class
        ax1 = axes[0]
        
        for idx, row in self.metrics_df.iterrows():
            classes = ['Hate', 'Offensive', 'Neutral']
            precisions = [row[f'{c}_Precision'] for c in classes]
            recalls = [row[f'{c}_Recall'] for c in classes]
            
            ax1.plot(recalls, precisions, marker='o', linewidth=2, markersize=10,
                    label=row['Experiment'], color=self.colors[idx], alpha=0.7)
            
            # Annotate class names
            for i, cls in enumerate(classes):
                ax1.annotate(cls[0], (recalls[i], precisions[i]), 
                           fontsize=8, ha='center', va='center',
                           color='white', fontweight='bold')
        
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)
        ax1.set_xlabel('Recall', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Precision', fontsize=11, fontweight='bold')
        ax1.set_title('(a) Precision-Recall Space', fontsize=12, fontweight='bold')
        ax1.legend(frameon=True, loc='lower left')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0.4, 1.05])
        ax1.set_ylim([0.4, 1.05])
        
        # Panel B: Class support distribution
        ax2 = axes[1]
        x = np.arange(len(self.metrics_df))
        width = 0.25
        
        for i, cls in enumerate(['Hate', 'Offensive', 'Neutral']):
            support = self.metrics_df[f'{cls}_Support'].values
            ax2.bar(x + i*width, support, width, label=cls, alpha=0.8)
        
        ax2.set_xlabel('Experiment', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Sample Count', fontsize=11, fontweight='bold')
        ax2.set_title('(b) Class Distribution', fontsize=12, fontweight='bold')
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(self.metrics_df['Experiment'], rotation=45, ha='right')
        ax2.legend(frameon=True)
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def print_summary(self):
        """Print results summary"""
        print("\n" + "="*80)
        print("RESULTS SUMMARY")
        print("="*80)
        
        print("\nOverall Performance:")
        print("-" * 80)
        cols = ['Experiment', 'Accuracy', 'Macro_Precision', 'Macro_Recall', 
                'Macro_F1', 'Weighted_F1']
        print(self.metrics_df[cols].to_string(index=False, float_format='%.4f'))
        
        print("\n\nPer-Class Performance:")
        print("-" * 80)
        for cls in ['Hate', 'Offensive', 'Neutral']:
            print(f"\n{cls}:")
            cols = ['Experiment', f'{cls}_Precision', f'{cls}_Recall', 
                   f'{cls}_F1', f'{cls}_Support']
            print(self.metrics_df[cols].to_string(index=False, float_format='%.4f'))
        
        print("\n\nBest Models:")
        print("-" * 80)
        metrics = ['Accuracy', 'Macro_F1', 'Weighted_F1']
        for metric in metrics:
            best_idx = self.metrics_df[metric].idxmax()
            print(f"{metric:15s}: {self.metrics_df.loc[best_idx, 'Experiment']:30s} "
                  f"({self.metrics_df.loc[best_idx, metric]:.4f})")
    
    def generate_latex_table(self):
        """Generate LaTeX table"""
        print("\n" + "="*80)
        print("LATEX TABLE")
        print("="*80 + "\n")
        
        latex = r"\begin{table}[h]" + "\n"
        latex += r"\centering" + "\n"
        latex += r"\caption{Performance metrics across experiments}" + "\n"
        latex += r"\label{tab:results}" + "\n"
        latex += r"\begin{tabular}{lcccccc}" + "\n"
        latex += r"\hline" + "\n"
        latex += r"\textbf{Experiment} & \textbf{Acc} & \textbf{Macro P} & \textbf{Macro R} & "
        latex += r"\textbf{Macro F1} & \textbf{Hate F1} & \textbf{Neutral F1} \\" + "\n"
        latex += r"\hline" + "\n"
        
        for _, row in self.metrics_df.iterrows():
            exp_name = row['Experiment'].replace('_', '\\_')
            latex += f"{exp_name} & "
            latex += f"{row['Accuracy']:.4f} & "
            latex += f"{row['Macro_Precision']:.4f} & "
            latex += f"{row['Macro_Recall']:.4f} & "
            latex += f"{row['Macro_F1']:.4f} & "
            latex += f"{row['Hate_F1']:.4f} & "
            latex += f"{row['Neutral_F1']:.4f} \\\\\n"
        
        latex += r"\hline" + "\n"
        latex += r"\end{tabular}" + "\n"
        latex += r"\end{table}"
        
        print(latex)
    
    def export_to_csv(self, output_path: str = "results.csv"):
        """Export to CSV"""
        self.metrics_df.to_csv(output_path, index=False, float_format='%.4f')
        print(f"\n✓ Results exported to: {output_path}")


# USAGE
if __name__ == "__main__":
    # Initialize
    base_path = r"C:\Users\amogh\Desktop\MLPRoject\experiments\runs"
    analyzer = MetricsAnalyzer(base_path)
    
    # Define experiment folders
    experiments = [
        "exp_001_sets_with_CE",
        "exp_002_sets_with_dpo", 
        "exp_003_individual_tweets",
        "exp_004_sets_with_att_dpo"
        # Add more as needed
    ]
    
    # Load data
    print("Loading experiments...")
    analyzer.load_experiments(experiments)
    
    if analyzer.experiments:
        # Print summary
        analyzer.print_summary()
        
        # Generate figures
        print("\n" + "="*80)
        print("GENERATING FIGURES")
        print("="*80)
        analyzer.create_figure_1()
        analyzer.create_figure_2()
        analyzer.create_figure_3()
        
        # Generate LaTeX table
        analyzer.generate_latex_table()
        
        # Export CSV
        analyzer.export_to_csv()
        
        print("\n" + "="*80)
        print("✅ COMPLETE!")
        print("="*80)
        print("\nGenerated files:")
        print("  • figure1_metrics.png - Overall performance")
        print("  • figure2_confusion.png - Confusion matrices")
        print("  • figure3_analysis.png - PR curves and distribution")
        print("  • results.csv - All metrics")
    else:
        print("\n❌ No experiments loaded!")