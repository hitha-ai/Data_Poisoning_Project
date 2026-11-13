import os
import csv
import numpy as np

# Cleaned up imports
from src.attack import simulate_label_flipping, simulate_feature_perturbation
from src.supervised_detector import detect_with_supervised_ai
from src.data_loader import load_and_preprocess_data
from src.detector import detect_poisoned_samples
from src.advanced_detectors import (
    detect_with_isolation_forest,
    detect_with_lof
)
from src.evaluate import train_and_evaluate

from src.visualization import (
    plot_pca_poisoning,
    plot_detection_confusion_matrix,
    plot_before_after_bar_chart,
    plot_network_graph
)


# --------------------------------------------------
# 1. DETECTION PERFORMANCE METRICS
# --------------------------------------------------

def calculate_detection_metrics(actual_indices, detected_indices, total_samples):
    actual = set(actual_indices)
    detected = set(detected_indices)

    tp = len(actual.intersection(detected))
    fp = len(detected - actual)
    fn = len(actual - detected)
    tn = total_samples - tp - fp - fn

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0

    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


# --------------------------------------------------
# 2. SAMPLE REMOVAL MITIGATION
# --------------------------------------------------

def evaluate_sample_removal(X_train, y_train_poisoned, detected_indices, X_test, y_test):
    total_samples = len(y_train_poisoned)
    keep_indices = np.array([i for i in range(total_samples) if i not in set(detected_indices)])

    if len(keep_indices) == 0:
        return None

    if hasattr(X_train, "iloc"):
        X_remaining = X_train.iloc[keep_indices]
    else:
        X_remaining = X_train[keep_indices]

    y_remaining = np.asarray(y_train_poisoned).flatten()[keep_indices]
    results = train_and_evaluate(X_remaining, y_remaining, X_test, y_test)
    return results["accuracy"]


# --------------------------------------------------
# 3. MAIN EXPERIMENT
# --------------------------------------------------

def main():
    os.makedirs("results", exist_ok=True)

    # Load dataset
    X_train, X_test, y_train, y_test = load_and_preprocess_data("data/glass.csv")
    total_samples = len(X_train)

    # --------------------------------------------------
    # CLEAN BASELINE
    # --------------------------------------------------
    print("\n========== CLEAN BASELINE ==========")
    clean_results = train_and_evaluate(X_train, y_train, X_test, y_test)
    print(f"Clean Accuracy : {clean_results['accuracy']:.4f}")
    print(f"Clean Precision: {clean_results['precision']:.4f}")
    print(f"Clean Recall   : {clean_results['recall']:.4f}")
    print(f"Clean F1-score : {clean_results['f1']:.4f}")

    # --------------------------------------------------
    # SINGLE EXPERIMENT FOR VISUALIZATIONS
    # --------------------------------------------------
    poison_rate = 0.15
    seed = 42

    print("\n========== VISUALIZATION EXPERIMENT ==========")
    print(f"Poisoning Rate: {poison_rate * 100}%")

    y_train_poisoned = simulate_label_flipping(y_train, poison_rate=poison_rate, random_state=seed)
    y_train_flat = np.asarray(y_train).flatten()
    y_poisoned_flat = np.asarray(y_train_poisoned).flatten()
    actual_poisoned_indices = np.where(y_train_flat != y_poisoned_flat)[0]

    detected_indices, y_train_corrected = detect_poisoned_samples(X_train, y_train_poisoned)
    poisoned_results = train_and_evaluate(X_train, y_train_poisoned, X_test, y_test)
    defended_results = train_and_evaluate(X_train, y_train_corrected, X_test, y_test)

    print(f"Poisoned Accuracy: {poisoned_results['accuracy']:.4f}")
    print(f"Corrected Accuracy: {defended_results['accuracy']:.4f}")

    print("\nGenerating visualizations...")
    plot_pca_poisoning(X_train, y_train, y_train_poisoned, detected_indices)
    plot_detection_confusion_matrix(actual_poisoned_indices, detected_indices, total_samples)
    plot_before_after_bar_chart(clean_results, poisoned_results, defended_results)
    plot_network_graph(X_train, y_train_poisoned, detected_indices)
    print("All four visualizations generated successfully.")

    # --------------------------------------------------
    # 50 EXPERIMENTS (25 Label Flip, 25 Feature Perturbation)
    # --------------------------------------------------
    print("\n========== RUNNING 50 EXPERIMENTS (2 ATTACKS) ==========")

    poison_rates = [0.05, 0.10, 0.15, 0.20, 0.30]
    seeds = [42, 7, 21, 100, 2026]
    attack_types = ["label_flipping", "feature_perturbation"]

    all_results = []

    for attack_type in attack_types:
        for rate in poison_rates:
            for seed in seeds:
                print(f"\nAttack: {attack_type} | Rate: {rate * 100}% | Seed: {seed}")

                # 1. Simulate Attack
                if attack_type == "label_flipping":
                    y_poisoned = simulate_label_flipping(y_train, poison_rate=rate, random_state=seed)
                    X_poisoned = X_train.copy()
                    actual_indices = np.where(np.asarray(y_train).flatten() != np.asarray(y_poisoned).flatten())[0]
                else:
                    X_poisoned, actual_indices = simulate_feature_perturbation(X_train, poison_rate=rate, random_state=seed)
                    y_poisoned = y_train.copy()

                # 2. Run Detection Methods (on the POISONED features and labels)
                knn_detected, y_corrected = detect_poisoned_samples(X_poisoned, y_poisoned)
                isolation_detected = detect_with_isolation_forest(X_poisoned)
                lof_detected = detect_with_lof(X_poisoned)
                supervised_detected = detect_with_supervised_ai(X_poisoned, y_poisoned, actual_indices, random_state=seed)

                detectors = {
                    "KNN": knn_detected,
                    "IsolationForest": isolation_detected,
                    "LOF": lof_detected,
                    "SupervisedAI": supervised_detected
                }

                # 3. Evaluate poisoned model
                poisoned_metrics = train_and_evaluate(X_poisoned, y_poisoned, X_test, y_test)

                # 4. Evaluate KNN label correction
                corrected_metrics = train_and_evaluate(X_poisoned, y_corrected, X_test, y_test)

                # 5. Record row
                row = {
                    "attack_type": attack_type,
                    "poison_rate": rate,
                    "seed": seed,
                    "poisoned_accuracy": poisoned_metrics["accuracy"],
                    "knn_corrected_accuracy": corrected_metrics["accuracy"]
                }

                for method, detected in detectors.items():
                    detection_metrics = calculate_detection_metrics(actual_indices, detected, total_samples)
                    removal_accuracy = evaluate_sample_removal(X_poisoned, y_poisoned, detected, X_test, y_test)

                    prefix = method.lower()
                    row[f"{prefix}_precision"] = detection_metrics["precision"]
                    row[f"{prefix}_recall"] = detection_metrics["recall"]
                    row[f"{prefix}_f1"] = detection_metrics["f1"]
                    row[f"{prefix}_fpr"] = detection_metrics["fpr"]
                    row[f"{prefix}_removal_accuracy"] = removal_accuracy if removal_accuracy is not None else ""

                # Round floats
                for key, value in row.items():
                    if isinstance(value, (float, np.floating)):
                        row[key] = round(float(value), 4)

                all_results.append(row)
                print(f"Poisoned Accuracy: {poisoned_metrics['accuracy']:.4f} | Supervised AI F1: {row['supervisedai_f1']:.4f}")

    # --------------------------------------------------
    # SAVE EXPERIMENT RESULTS TO CSV
    # --------------------------------------------------
    csv_path = "results/experiment_results.csv"
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nExperiment records saved to: {csv_path}")

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------
    print("\n========== FINAL EXPERIMENT SUMMARY ==========")
    summary_metrics = [
        "poisoned_accuracy", "knn_corrected_accuracy", 
        "knn_f1", "isolationforest_f1", "lof_f1", "supervisedai_f1",
        "supervisedai_removal_accuracy"
    ]

    for attack_type in attack_types:
        print(f"\n================ {attack_type.upper()} ================")
        for rate in poison_rates:
            rate_results = [row for row in all_results if row["poison_rate"] == rate and row["attack_type"] == attack_type]
            print(f"--- Rate: {rate * 100}% ---")
            for metric in summary_metrics:
                values = [float(row[metric]) for row in rate_results if row[metric] != ""]
                if values:
                    print(f"  {metric}: Mean = {np.mean(values):.4f}, Std = {np.std(values):.4f}")

    print("\n========== ALL EXPERIMENTS COMPLETED ==========")


if __name__ == "__main__":
    main()