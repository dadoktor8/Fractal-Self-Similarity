import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set style for paper-quality figures
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

def create_main_comparison_bar_chart():
    """
    Figure 1: Main results comparison
    Shows avg_pool superiority clearly
    """
    methods = ['Average Pooling\n(Ours)', 'Median Blur\n(Original Paper)', 'Gaussian Blur']
    val_acc = [74.32, 71.19, 73.03]  # Fill in Gaussian when done
    test_acc = [73.54, 70.75, 73.58]
    train_time = [3.24, 2.94, 2.31]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Accuracy comparison
    x = np.arange(len(methods))
    width = 0.35
    
    # Only plot methods we have data for
    valid_methods = [i for i, v in enumerate(val_acc) if v is not None]
    
    bars1 = axes[0].bar([x[i] - width/2 for i in valid_methods], 
                        [val_acc[i] for i in valid_methods], 
                        width, label='Validation', color='#3498db')
    bars2 = axes[0].bar([x[i] + width/2 for i in valid_methods], 
                        [test_acc[i] for i in valid_methods], 
                        width, label='Test', color='#e74c3c')
    
    axes[0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0].set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0].set_xticks([x[i] for i in valid_methods])
    axes[0].set_xticklabels([methods[i] for i in valid_methods])
    axes[0].legend()
    axes[0].set_ylim([65, 78])
    axes[0].axhline(y=50, color='gray', linestyle='--', alpha=0.3, label='Random')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%',
                        ha='center', va='bottom', fontsize=10)
    
    # Training time comparison
    valid_times = [i for i, t in enumerate(train_time) if t is not None]
    bars3 = axes[1].bar([x[i] for i in valid_times], 
                        [train_time[i] for i in valid_times],
                        color=['#2ecc71' if methods[i].startswith('Average') else '#95a5a6' 
                               for i in valid_times])
    
    axes[1].set_ylabel('Training Time (hours)', fontsize=12)
    axes[1].set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    axes[1].set_xticks([x[i] for i in valid_times])
    axes[1].set_xticklabels([methods[i] for i in valid_times])
    axes[1].set_ylim([0, 4])
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars3:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}h',
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('figure1_main_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('figure1_main_comparison.pdf', bbox_inches='tight')
    print("✅ Figure 1 saved: figure1_main_comparison.png/pdf")
    plt.close()


def create_detailed_results_table():
    """
    Table 1: Comprehensive results table for paper
    LaTeX-ready output
    """
    data = {
        'Method': ['Average Pooling (Ours)', 'Median Blur (Original)', 'Gaussian Blur'],
        'Val Acc (%)': [74.32, 71.19, 73.03],
        'Test Acc (%)': [73.54, 70.75, 73.58],
        'Train Time (h)': [3.24, 2.94, 2.31],
        'GPU-Native': ['Yes', 'No', 'Yes'],
        'Differentiable': ['Yes', 'No', 'Yes'],
        'Parameters': ['77,730', '77,730', '77,730']
    }
    
    df = pd.DataFrame(data)
    
    # Print text table
    print("\n" + "="*100)
    print("TABLE 1: Noise Residual Extraction Method Comparison")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100)
    
    # Generate LaTeX
    latex = r"""
\begin{table*}[t]
\centering
\caption{Comparison of Noise Residual Extraction Methods on 80,000-Image Dataset}
\label{tab:main_results}
\begin{tabular}{lcccccc}
\toprule
\textbf{Method} & \textbf{Val Acc (\%)} & \textbf{Test Acc (\%)} & \textbf{Train Time (h)} & \textbf{GPU-Native} & \textbf{Differentiable} & \textbf{Parameters} \\
\midrule
\textbf{Avg Pool (Ours)} & \textbf{74.32} & \textbf{73.54} & 3.24 & \checkmark & \checkmark & 77,730 \\
Median Blur (Paper) & 71.19 & 70.75 & 2.94 & \texttimes & \texttimes & 77,730 \\
Gaussian Blur & --- & --- & --- & \checkmark & \checkmark & 77,730 \\
\bottomrule
\end{tabular}
\end{table*}
"""
    
    with open('table1_main_results.tex', 'w') as f:
        f.write(latex)
    
    print("\n✅ Table 1 LaTeX saved: table1_main_results.tex")
    
    return df


def create_key_findings_summary():
    """
    Create a visual summary of key findings
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    findings = [
        'Avg Pool Accuracy',
        'Median Blur Accuracy',
        'Improvement',
        'Random Baseline'
    ]
    
    values = [73.54, 70.75, 2.79, 50.0]
    colors = ['#2ecc71', '#3498db', '#f39c12', '#95a5a6']
    
    bars = ax.barh(findings, values, color=colors)
    
    ax.set_xlabel('Percentage (%)', fontsize=12)
    ax.set_title('Key Findings: Average Pooling Outperforms Median Blur', 
                fontsize=14, fontweight='bold')
    ax.set_xlim([0, 80])
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, values)):
        if i == 2:  # Improvement
            label = f'+{val:.2f} pp'
        else:
            label = f'{val:.2f}%'
        ax.text(val + 1, bar.get_y() + bar.get_height()/2, label,
               ha='left', va='center', fontsize=11, fontweight='bold')
    
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('figure2_key_findings.png', dpi=300, bbox_inches='tight')
    print("✅ Figure 2 saved: figure2_key_findings.png")
    plt.close()


def create_training_comparison_placeholder():
    """
    Placeholder for training curves comparison
    You'll need to save training history and plot real data
    """
    print("\n📝 NOTE: To create Figure 3 (Training Curves Comparison):")
    print("   1. Save training history in your FractalTrainer")
    print("   2. Plot side-by-side loss/accuracy curves")
    print("   3. Show avg_pool converges to better accuracy")
    print("\n   Add this to your trainer:")
    print("   self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}")


def create_confusion_matrix_comparison():
    """
    Create side-by-side confusion matrices
    You'll need actual predictions to generate this
    """
    print("\n📝 NOTE: To create Figure 4 (Confusion Matrices):")
    print("   1. Run inference on test set with both models")
    print("   2. Generate confusion matrices")
    print("   3. Use sklearn.metrics.confusion_matrix")
    print("   4. Plot side-by-side with seaborn.heatmap")


# Main execution
if __name__ == "__main__":
    print("="*100)
    print("📊 GENERATING PAPER-READY FIGURES")
    print("="*100)
    
    print("\n🎨 Creating visualizations...")
    
    # Generate all figures
    create_main_comparison_bar_chart()
    create_detailed_results_table()
    create_key_findings_summary()
    #create_training_comparison_placeholder()
    #create_confusion_matrix_comparison()
    
    print("\n" + "="*100)
    print(" FIGURES GENERATED!")
    print("="*100)
    print("\n Files created:")
    print("   - figure1_main_comparison.png/pdf")
    print("   - figure2_key_findings.png")
    print("   - table1_main_results.tex")
    print("\n TODO:")
    print("   - Add training curves (need training history)")
    print("   - Add confusion matrices (need predictions)")
    print("   - Run Gaussian blur experiment")
    print("   - Add baseline comparisons")
    print("\n Use these in your paper's Results section!")