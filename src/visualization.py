import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import networkx as nx
from sklearn.neighbors import kneighbors_graph

# Ensure a results folder exists to save the images
os.makedirs('results', exist_ok=True)

def plot_pca_poisoning(X_train, y_train_original, y_train_poisoned, detected_indices, save_path='results/pca_poisoning.png'):
    """1. PCA Scatter Plot: Shows clean vs poisoned vs detected data."""
    print("Generating PCA Visualization...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train)
    
    plt.figure(figsize=(10, 6))
    
    # Plot normal data points based on original labels
    for label in np.unique(y_train_original):
        mask = y_train_original == label
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=f'Class {label}', alpha=0.4, s=30)
    
    # Highlight actual poisoned points (where original != poisoned)
    poisoned_mask = y_train_original != y_train_poisoned
    plt.scatter(X_pca[poisoned_mask, 0], X_pca[poisoned_mask, 1], 
                color='red', marker='x', s=100, label='Actual Poisoned Data')
    
    # Highlight what your algorithm detected
    if len(detected_indices) > 0:
        detected_indices = list(detected_indices)
        plt.scatter(X_pca[detected_indices, 0], X_pca[detected_indices, 1], 
                    facecolors='none', edgecolors='lime', s=150, linewidth=2, label='Detected by Algorithm')

    plt.title('Data Poisoning Detection: PCA Projection')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_detection_confusion_matrix(actual_poisoned_indices, detected_indices, total_samples, save_path='results/detection_confusion_matrix.png'):
    """2. Confusion Matrix: Specifically for the detection algorithm."""
    print("Generating Detection Confusion Matrix...")
    
    # Create a binary array: 1 if poisoned, 0 if clean
    actual_binary = np.zeros(total_samples)
    actual_binary[list(actual_poisoned_indices)] = 1
    
    detected_binary = np.zeros(total_samples)
    if len(detected_indices) > 0:
        detected_binary[list(detected_indices)] = 1
        
    cm = confusion_matrix(actual_binary, detected_binary)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicted Clean', 'Predicted Poisoned'],
                yticklabels=['Actual Clean', 'Actual Poisoned'])
    plt.title('Detection Algorithm Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()



def plot_before_after_bar_chart(
    clean_results,
    poisoned_results,
    defended_results,
    save_path='results/before_after_comparison.png'
):
    """Compares model performance before and after mitigation."""

    print("Generating Before/After Bar Chart...")

    # Use the actual metric keys returned by evaluate.py
    metrics = ['accuracy', 'precision', 'recall', 'f1']

    clean_scores = [clean_results[m] for m in metrics]
    poisoned_scores = [poisoned_results[m] for m in metrics]
    defended_scores = [defended_results[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width,
        clean_scores,
        width,
        label='Clean Model',
        color='green',
        alpha=0.7
    )

    ax.bar(
        x,
        poisoned_scores,
        width,
        label='Poisoned Model',
        color='red',
        alpha=0.7
    )

    ax.bar(
        x + width,
        defended_scores,
        width,
        label='Defended Model',
        color='blue',
        alpha=0.7
    )

    ax.set_ylabel('Scores')
    ax.set_title('Model Performance: Clean vs Poisoned vs Defended')

    ax.set_xticks(x)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-score'])

    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()



def plot_network_graph(X_train, y_train_poisoned, detected_indices, save_path='results/network_graph.png'):
    """4. Graph Visualization: Shows structural connections."""
    print("Generating NetworkX Graph Visualization...")
    # Build a KNN graph
    adj_matrix = kneighbors_graph(X_train, n_neighbors=5, mode='connectivity')
    G = nx.from_scipy_sparse_array(adj_matrix)
    
    plt.figure(figsize=(10, 8))
    # Position nodes using spring layout
    pos = nx.spring_layout(G, seed=42)
    
    # Draw base graph
    nx.draw_networkx_edges(G, pos, alpha=0.1)
    
    # Draw nodes
    nodes = nx.draw_networkx_nodes(G, pos, node_color=y_train_poisoned, cmap=plt.cm.tab10, node_size=50, alpha=0.6)
    
    # Highlight detected poisoned nodes
    if len(detected_indices) > 0:
        nx.draw_networkx_nodes(G, pos, nodelist=list(detected_indices), node_color='red', node_size=80, label='Detected Suspicious')
        
    plt.title('Data Graph: Detected Poisoning Clusters')
    plt.legend()
    plt.axis('off')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()