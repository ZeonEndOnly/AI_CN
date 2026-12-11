# Save as: analyze_dataset_distribution.py
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import networkx as nx
from collections import Counter

# --- Constants (Should match your other scripts) ---
SEQUENCE_LENGTH = 15
CLASS_LABELS = {
    0: 'BENIGN', 1: 'DDoS', 2: 'DoS Hulk', 3: 'PortScan',
    4: 'Brute Force', 5: 'Infiltration', 6: 'Bot', 7: 'Web Attack',
}
DEFAULT_DATASET_PATH = r'vm_shared\CIC-IDS-2017\processed_graphs_cicids\graphs_cicids_multiclass_60s_window.pkl'

def analyze_and_plot_distribution(dataset_path):
    """
    Loads the graph dataset, calculates the class distribution, and
    generates a bar chart to visualize it.

    Args:
        dataset_path (str): The path to the processed graph dataset (.pkl file).
    """
    print(f"Loading dataset from: {dataset_path}")
    try:
        with open(dataset_path, "rb") as f:
            graphs = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Dataset file not found at {dataset_path}")
        return
    
    print("Calculating class labels for each sequence...")
    # This logic pre-calculates the label for every possible sequence in the dataset
    all_indices = list(range(len(graphs) - SEQUENCE_LENGTH + 1))
    sequence_labels = []
    for i in tqdm(all_indices, desc="Analyzing Sequences"):
        seq = graphs[i:i+SEQUENCE_LENGTH]
        all_labels_in_seq = [label for g in seq for label in nx.get_edge_attributes(g['graph'], 'label_id').values()]
        
        # Assign the label of the most severe attack, or BENIGN if no attacks exist
        if all_labels_in_seq:
            sequence_labels.append(max(all_labels_in_seq))
        else:
            sequence_labels.append(0)

    # Count the occurrences of each class
    label_counts = Counter(sequence_labels)

    # Prepare data for plotting
    sorted_labels = sorted(label_counts.keys())
    class_names = [CLASS_LABELS.get(lbl, f"Unknown-{lbl}") for lbl in sorted_labels]
    counts = [label_counts[lbl] for lbl in sorted_labels]
    total_samples = sum(counts)
    percentages = [(count / total_samples) * 100 for count in counts]

    print("\n--- Dataset Class Distribution ---")
    for i in range(len(class_names)):
        print(f"  {class_names[i]:<15} | Count: {counts[i]:<7} | Percentage: {percentages[i]:.4f}%")
    print("------------------------------------")
    print(f"  Total Sequences: {total_samples}\n")

    # --- Plotting ---
    print("Generating distribution chart...")
    plt.figure(figsize=(12, 8))
    ax = sns.barplot(x=counts, y=class_names, palette="viridis", orient='h')

    plt.title('Dataset Class Distribution', fontsize=18, fontweight='bold')
    plt.xlabel('Number of Sequences (Log Scale)', fontsize=14)
    plt.ylabel('Class', fontsize=14)
    plt.xscale('log')  # Use a log scale for better visualization of imbalance
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # Add text labels (count and percentage) to the bars
    for i, v in enumerate(counts):
        label_text = f"{v} ({percentages[i]:.2f}%)"
        ax.text(v * 1.1, i, label_text, color='black', va='center', fontsize=11)

    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    output_filename = 'dataset_class_distribution.png'
    plt.savefig(output_filename)
    print(f"Chart saved to {output_filename}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze and visualize the class distribution of the processed graph dataset.')
    parser.add_argument(
        '--dataset_path',
        type=str,
        default=DEFAULT_DATASET_PATH,
        help='Path to the processed graph dataset (.pkl) file.'
    )
    args = parser.parse_args()
    analyze_and_plot_distribution(args.dataset_path)