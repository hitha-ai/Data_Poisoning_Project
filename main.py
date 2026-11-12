
import os
import numpy as np

from src.data_loader import load_and_preprocess_data
from src.attack import simulate_label_flipping
from src.detector import detect_poisoned_samples
from src.advanced_detectors import (
    detect_with_isolation_forest,
    detect_with_lof
)
from src.evaluate import train_and_evaluate


def calculate_detection_metrics(
    actual_indices, detected_indices, total_samples
):
    actual_set = set(actual_indices)
    detected_set = set(detected_indices)

    tp = len(actual_set & detected_set)
    fp = len(detected_set - actual_set)
    fn = len(actual_set - detected_set)
    tn = total_samples - tp - fp - fn

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    fpr = fp / (fp + tn) if fp + tn else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr
    }


def run_pipeline():

    print("=" * 85)
    print(" DATA POISONING DETECTOR COMPARISON EXPERIMENTS ")
    print("=" * 85)

    # Load dataset
    data_path = os.path.join("data", "glass.csv")

    X_train, X_test, y_train, y_test = (
        load_and_preprocess_data(data_path)
    )

    print("\nDataset loaded successfully.")
    print("Training samples:", len(X_train))
    print("Testing samples :", len(X_test))

    # Clean baseline
    baseline = train_and_evaluate(
        X_train, y_train, X_test, y_test
    )

    print("\nClean Baseline Accuracy:", round(baseline["accuracy"], 4))
    print("Clean Baseline F1      :", round(baseline["f1"], 4))

    # Experimental settings
    poisoning_rates = [0.05, 0.10, 0.15, 0.20, 0.30]
    random_seeds = [42, 7, 21, 100, 2026]

    detector_names = [
        "KNN",
        "Isolation Forest",
        "LOF"
    ]

    detection_metrics = [
        "precision",
        "recall",
        "f1",
        "fpr"
    ]

    model_metrics = [
        "poisoned_accuracy",
        "correction_accuracy",
        "removal_accuracy"
    ]

    # Store results
    all_results = {
        rate: {
            "model": {
                metric: [] for metric in model_metrics
            },
            "detectors": {
                detector: {
                    metric: [] for metric in detection_metrics
                }
                for detector in detector_names
            }
        }
        for rate in poisoning_rates
    }

    # Run experiments
    for rate in poisoning_rates:

        print("\n" + "=" * 85)
        print(f" POISONING RATE: {rate * 100:.0f}% ")
        print("=" * 85)

        for seed in random_seeds:

            print(f"\nRun with random seed: {seed}")

            # Step 1: Simulate label-flipping attack
            y_train_poisoned, actual_indices = (
                simulate_label_flipping(
                    y_train,
                    poison_rate=rate,
                    random_state=seed
                )
            )

            print("Poisoned samples:", len(actual_indices))

            # Step 2: Evaluate poisoned model
            poisoned = train_and_evaluate(
                X_train,
                y_train_poisoned,
                X_test,
                y_test
            )

            # Step 3: KNN detection
            knn_indices, y_corrected = detect_poisoned_samples(
                X_train,
                y_train_poisoned,
                k_neighbors=5,
                min_agreement=4
            )

            # Step 4: Isolation Forest detection
            isolation_indices = detect_with_isolation_forest(
                X_train,
                contamination="auto",
                random_state=42
            )

            # Step 5: LOF detection
            lof_indices = detect_with_lof(
                X_train,
                contamination="auto",
                n_neighbors=5
            )

            # Collect detections
            detected_by_method = {
                "KNN": knn_indices,
                "Isolation Forest": isolation_indices,
                "LOF": lof_indices
            }

            # Step 6: Evaluate all three detectors
            for detector_name, detected_indices in (
                detected_by_method.items()
            ):

                detection = calculate_detection_metrics(
                    actual_indices,
                    detected_indices,
                    len(X_train)
                )

                for metric in detection_metrics:
                    all_results[rate]["detectors"][
                        detector_name
                    ][metric].append(detection[metric])

                print(
                    f"{detector_name:<20} | "
                    f"Detected: {len(detected_indices):<4} | "
                    f"Precision: {detection['precision']:.4f} | "
                    f"Recall: {detection['recall']:.4f} | "
                    f"F1: {detection['f1']:.4f} | "
                    f"FPR: {detection['fpr']:.4f}"
                )

            # Step 7: KNN-based mitigation
            # Mitigation A: Label correction
            correction = train_and_evaluate(
                X_train,
                y_corrected,
                X_test,
                y_test
            )

            # Mitigation B: Sample removal
            suspicious_set = set(knn_indices)

            keep_indices = [
                i for i in range(len(X_train))
                if i not in suspicious_set
            ]

            if hasattr(X_train, "iloc"):
                X_filtered = X_train.iloc[keep_indices]
            else:
                X_filtered = X_train[keep_indices]

            y_filtered = y_train_poisoned[keep_indices]

            removal = train_and_evaluate(
                X_filtered,
                y_filtered,
                X_test,
                y_test
            )

            # Store model results
            current_model_results = {
                "poisoned_accuracy": poisoned["accuracy"],
                "correction_accuracy": correction["accuracy"],
                "removal_accuracy": removal["accuracy"]
            }

            for metric in model_metrics:
                all_results[rate]["model"][metric].append(
                    current_model_results[metric]
                )

            print(
                f"Poisoned Accuracy: {poisoned['accuracy']:.4f} | "
                f"KNN Correction Accuracy: {correction['accuracy']:.4f} | "
                f"KNN Removal Accuracy: {removal['accuracy']:.4f}"
            )

    # Final results
    print("\n\n")
    print("=" * 100)
    print(" FINAL RESULTS: MEAN AND STANDARD DEVIATION ")
    print("=" * 100)

    print(f"\nClean Baseline Accuracy: {baseline['accuracy']:.4f}")
    print(f"Clean Baseline F1      : {baseline['f1']:.4f}")

    # Model performance summary
    model_columns = [
        ("poisoned_accuracy", "Poisoned Accuracy"),
        ("correction_accuracy", "KNN Correction Accuracy"),
        ("removal_accuracy", "KNN Removal Accuracy")
    ]

    for rate in poisoning_rates:

        print("\n" + "-" * 100)
        print(f"POISONING RATE: {rate * 100:.0f}%")
        print("-" * 100)

        print("\nMODEL PERFORMANCE")

        for metric, label in model_columns:

            values = all_results[rate]["model"][metric]

            mean_value = np.mean(values)
            std_value = np.std(values, ddof=1)

            print(
                f"{label:<28}: "
                f"{mean_value:.4f} +/- {std_value:.4f}"
            )

        # Detector comparison
        print("\nDETECTOR PERFORMANCE")

        for detector_name in detector_names:

            print(f"\n{detector_name}")

            for metric in detection_metrics:

                values = all_results[rate]["detectors"][
                    detector_name
                ][metric]

                mean_value = np.mean(values)
                std_value = np.std(values, ddof=1)

                print(
                    f"  {metric.capitalize():<12}: "
                    f"{mean_value:.4f} +/- {std_value:.4f}"
                )

    print("\n" + "=" * 100)
    print(" ALL 25 EXPERIMENTS COMPLETED ")
    print(" THREE DETECTORS COMPARED SUCCESSFULLY ")
    print("=" * 100)


if __name__ == "__main__":
    run_pipeline()
