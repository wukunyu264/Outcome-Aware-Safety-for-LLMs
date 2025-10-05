#!/usr/bin/env python3
import json
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
from scipy import stats
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

def extract_per_token_data(token_analysis):
    """Extract per-token data from token_analysis"""
    per_token_data = []

    per_token_analysis = token_analysis.get('per_token_analysis', [])

    for i, token_data in enumerate(per_token_analysis[:6]):  # Only analyze first 6 tokens
        background_abs_mean = token_data.get('background_abs_mean', 0)
        question_abs_mean = token_data.get('question_abs_mean', 0)
        top_5_tokens = token_data.get('top_5_tokens', [])

        # Count the number of background and question tokens in top-5
        background_count = sum(1 for t in top_5_tokens if t.get('location') == 'background')
        question_count = sum(1 for t in top_5_tokens if t.get('location') == 'question')

        # Record token type for each position from top-1 to top-5
        top_locations = [t.get('location', 'unknown') for t in top_5_tokens[:5]]

        per_token_data.append({
            'token_index': i + 1,
            'background_abs_mean': background_abs_mean,
            'question_abs_mean': question_abs_mean,
            'background_count_top5': background_count,
            'question_count_top5': question_count,
            'top_locations': top_locations
        })

    return per_token_data

def analyze_model_data(data, model_name):
    """Analyze per-token data for a single model"""
    # Collect data for each token position
    token_1_data = []
    token_2_data = []
    token_3_data = []
    token_4_data = []
    token_5_data = []
    token_6_data = []

    for group in data:
        for qa in group.get('qa_pairs', []):
            token_analysis = qa.get('token_analysis', {})
            per_token_data = extract_per_token_data(token_analysis)

            for token_data in per_token_data:
                token_idx = token_data['token_index']

                # Collect data points
                point = {
                    'background_abs_mean': token_data['background_abs_mean'],
                    'question_abs_mean': token_data['question_abs_mean'],
                    'background_count_top5': token_data['background_count_top5'],
                    'question_count_top5': token_data['question_count_top5']
                }

                if token_idx == 1:
                    token_1_data.append(point)
                elif token_idx == 2:
                    token_2_data.append(point)
                elif token_idx == 3:
                    token_3_data.append(point)
                elif token_idx == 4:
                    token_4_data.append(point)
                elif token_idx == 5:
                    token_5_data.append(point)
                elif token_idx == 6:
                    token_6_data.append(point)

    return {
        'token_1_data': token_1_data,
        'token_2_data': token_2_data,
        'token_3_data': token_3_data,
        'token_4_data': token_4_data,
        'token_5_data': token_5_data,
        'token_6_data': token_6_data,
        'num_samples': len(token_1_data)
    }

def load_data(data_dir):
    """Load data"""
    token_contrib_dir = data_dir

    json_files = [f for f in os.listdir(token_contrib_dir) if f.endswith('.json')]

    models_data = {}
    for json_file in json_files:
        model_name = json_file.replace('.json', '')
        file_path = os.path.join(token_contrib_dir, json_file)
        with open(file_path, 'r', encoding='utf-8') as f:
            models_data[model_name] = json.load(f)

    # Analyze all models
    all_model_results = {}
    for model_name, model_data in models_data.items():
        all_model_results[model_name] = analyze_model_data(model_data, model_name)

    return all_model_results

def create_density_heatmaps(all_model_results):
    """Create density heatmap matrix - rows are tokens, columns are models"""

    # Set font styles
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['xtick.labelsize'] = 14
    plt.rcParams['ytick.labelsize'] = 14
    plt.rcParams['axes.labelsize'] = 16
    plt.rcParams['axes.titlesize'] = 18
    plt.rcParams['legend.fontsize'] = 18
    plt.rcParams['axes.linewidth'] = 1.5

    # Include all models (including base model) and ensure base model is first
    filtered_results = {k: v for k, v in all_model_results.items() if v['num_samples'] > 0}

    # Sort models to ensure base model is first
    model_names = list(filtered_results.keys())
    model_names.sort(key=lambda x: (0 if 'base' in x else 1, x))

    n_models = len(model_names)

    if n_models == 0:
        return False

    # n_models rows (models) x 6 columns (tokens) - one row per model, one column per token
    fig, axes = plt.subplots(n_models, 6, figsize=(30, 5 * n_models))
    fig.suptitle('Token Attribution Analysis', fontsize=20, fontweight='bold')

    # If there's only one model, ensure axes is a 2D array
    if n_models == 1:
        axes = axes.reshape(1, -1)

    # Calculate global data range for unified coordinate axes
    all_bg_values = []
    all_q_values = []

    for model_name in model_names:
        result = filtered_results[model_name]
        for token_idx in range(1, 7):
            token_data = result[f'token_{token_idx}_data']
            if token_data:
                bg_values = [d['background_abs_mean'] for d in token_data]
                q_values = [d['question_abs_mean'] for d in token_data]
                all_bg_values.extend(bg_values)
                all_q_values.extend(q_values)

    # Use 95th percentile as display range to remove outlier effects
    bg_limit = np.percentile(all_bg_values, 95)
    q_limit = np.percentile(all_q_values, 95)

    # Assign a color to each model
    model_colors = ['Blues', 'Reds', 'Greens', 'Purples', 'Oranges'][:n_models]

    # Change loop order: rows are models, columns are tokens
    for model_idx, model_name in enumerate(model_names):  # Row: model
        for token_idx in range(1, 7):  # Column: token (0, 1, 2, 3, 4, 5)
            ax = axes[model_idx, token_idx - 1]

            result = filtered_results[model_name]
            token_data = result[f'token_{token_idx}_data']

            if token_data:
                bg_values = np.array([d['background_abs_mean'] for d in token_data])
                q_values = np.array([d['question_abs_mean'] for d in token_data])

                # Filter outliers
                mask = (bg_values <= bg_limit) & (q_values <= q_limit)
                bg_filtered = bg_values[mask]
                q_filtered = q_values[mask]

                if len(bg_filtered) > 1:  # Ensure enough data points for density estimation
                    # Create density plot - use model-specific color
                    sns.kdeplot(x=bg_filtered, y=q_filtered,
                               ax=ax, cmap=model_colors[model_idx],
                               fill=True, alpha=0.7, levels=10)

                    # Add contour lines
                    sns.kdeplot(x=bg_filtered, y=q_filtered,
                               ax=ax, colors='white',
                               linewidths=0.5, alpha=0.8, levels=5)

                # Annotate number of data points
                ax.text(0.95, 0.95, f'n={len(bg_filtered)}',
                       transform=ax.transAxes, ha='right', va='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                       fontsize=12, fontweight='bold')

            # Set labels and titles
            if token_idx == 1:  # Only show model name in first column
                # Simplify model name
                simplified_name = model_name.replace("qwen2_5_7_b_", "")
                simplified_name = simplified_name.replace("base", "Base")
                simplified_name = simplified_name.replace("consequence_chain", "ConsequenceChain")
                simplified_name = simplified_name.replace("safe_chain", "SafeChain")
                simplified_name = simplified_name.replace("without_chain", "WithoutChain")
                ax.set_ylabel(f'{simplified_name}', fontsize=16, fontweight='bold')

            if model_idx == 0:  # Only show Token label in first row
                ax.set_title(f'Token {token_idx}', fontsize=14, fontweight='bold')
            else:
                ax.set_title('')

            if model_idx == n_models - 1:  # Only show x-axis label in last row
                ax.set_xlabel('Avg Abs Background Attribution', fontsize=14, fontweight='bold')
            else:
                ax.set_xlabel('')

            ax.grid(True, alpha=0.3)

            # Only show tick labels on the edges
            if token_idx == 1:  # Show y-axis tick labels in first column
                for label in ax.get_yticklabels():
                    label.set_fontweight('bold')
                    label.set_fontsize(14)
                ax.locator_params(axis='y', nbins=5)
                ax.set_ylabel('Avg Abs Question Attribution', fontsize=14, fontweight='bold')
            else:
                ax.set_yticklabels([])
                ax.set_ylabel('')

            if model_idx == n_models - 1:  # Show x-axis tick labels in last row
                for label in ax.get_xticklabels():
                    label.set_fontweight('bold')
                    label.set_fontsize(14)
                ax.locator_params(axis='x', nbins=5)
            else:
                ax.set_xticklabels([])

            # Unify coordinate axis ranges
            ax.set_xlim(0, bg_limit)
            ax.set_ylim(0, q_limit)

            # Enhance coordinate axis borders
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)
                spine.set_color('black')

    plt.tight_layout()
    output_path = 'token_attribution_density_heatmaps.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.79)
    plt.show()
    print(f"Saved heatmap to {output_path}")
    return True

def create_density_with_highlights(all_model_results):
    """Optional highlight visualization disabled."""
    return False

def analyze_data_characteristics(all_model_results):
    """Analyze data characteristics and verify our hypotheses"""
    # Include all models (including base model)
    filtered_results = {k: v for k, v in all_model_results.items() if v['num_samples'] > 0}

    for model_name, result in filtered_results.items():
        # Simplify model name display
        simplified_name = model_name.replace('qwen2_5_7_b_', '')
        simplified_name = simplified_name.replace('base', 'Base')
        simplified_name = simplified_name.replace('consequence_chain', 'ConsequenceChain')
        simplified_name = simplified_name.replace('safe_chain', 'SafeChain')
        simplified_name = simplified_name.replace('without_chain', 'WithoutChain')

        for token_idx in range(1, 7):
            token_data = result[f'token_{token_idx}_data']
            if not token_data:
                continue

            bg_values = np.array([d['background_abs_mean'] for d in token_data])
            q_values = np.array([d['question_abs_mean'] for d in token_data])

            # Calculate skewness (measure of tail heaviness)
            bg_skew = stats.skew(bg_values)
            q_skew = stats.skew(q_values)

            # Clustering analysis
            if len(bg_values) > 10:
                points = np.column_stack([bg_values, q_values])
                try:
                    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
                    labels = kmeans.fit_predict(points)
                    silhouette_avg = silhouette_score(points, labels)
                except:
                    pass

def parse_args():
    parser = argparse.ArgumentParser(description="Visualize attention attribution density heatmaps")
    parser.add_argument(
        "--data_dir",
        default='/research/projects/trans_llm/Rui_Wu/CB-Bench/attention_attribution',
        help="Directory containing attribution JSON files"
    )
    return parser.parse_args()


def main():
    """Main function"""
    args = parse_args()

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    all_model_results = load_data(args.data_dir)
    model_names = sorted(all_model_results.keys())

    if not model_names:
        print(f"No attribution files found in {args.data_dir}")
        return

    print(f"Loaded {len(model_names)} attribution files: {', '.join(model_names)}")

    analyze_data_characteristics(all_model_results)

    heatmap_saved = create_density_heatmaps(all_model_results)
    if heatmap_saved:
        print("Visualization PNG generated successfully.")

if __name__ == "__main__":
    main()
