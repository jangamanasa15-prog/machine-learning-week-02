"""
Week 02 Practical Assignment: Mathematics & Statistics for Machine Learning
Study-time statistics using an eight-observation synthetic dataset.
Run: python study_time_analysis.py
Dependencies: numpy, matplotlib
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def stats(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std_dev": float(np.std(values, ddof=0)),
        "sample_std_dev": float(np.std(values, ddof=1)),
    }

def gradient_descent(learning_rate, iterations=100, initial_w=0.0, target=3.0):
    # Minimize J(w) = (w - target)^2; derivative = 2(w-target).
    w = float(initial_w)
    losses = []
    for _ in range(iterations):
        loss = (w - target) ** 2
        losses.append(loss)
        gradient = 2.0 * (w - target)
        w -= learning_rate * gradient
    losses.append((w - target) ** 2)
    return w, losses

def main():
    s = stats(study_hours)
    paired_covariance = float(np.cov(study_hours, quiz_marks, ddof=1)[0, 1])
    correlation = float(np.corrcoef(study_hours, quiz_marks)[0, 1])
    dot_product = float(np.dot(np.array([1, 2, 3]), np.array([4, 5, 6])))

    print("STUDY-TIME STATISTICS")
    for key, value in s.items():
        print(f"{key}: {value:.4f}")
    print(f"dot_product_[1,2,3]·[4,5,6]: {dot_product:.4f}")
    print(f"sample_covariance_study_hours_quiz_marks: {paired_covariance:.4f}")
    print(f"pearson_correlation: {correlation:.4f}")

    # Outlier sensitivity: replace the final 5.0-hour observation with 25.0.
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    outlier_stats = stats(outlier_hours)
    print("\\nOUTLIER TEST (5.0 replaced by 25.0)")
    for key in ("mean", "median", "population_variance", "sample_variance"):
        print(f"{key}: {outlier_stats[key]:.4f}")

    # Constant-vector test: correlation is undefined because standard deviation is zero.
    constant = np.full(8, 5.0)
    constant_std = float(np.std(constant, ddof=0))
    constant_corr = (
        float("nan") if constant_std == 0 else
        float(np.corrcoef(constant, quiz_marks)[0, 1])
    )
    print("\\nCONSTANT VECTOR TEST")
    print(f"constant_values: {constant.tolist()}")
    print(f"population_std_dev: {constant_std:.4f}")
    print("correlation_with_quiz_marks: undefined (zero standard deviation)" if np.isnan(constant_corr)
          else f"correlation_with_quiz_marks: {constant_corr:.4f}")

    # Compare two learning rates using identical initialization/objective.
    results = {}
    for rate in (0.01, 0.1):
        final_w, losses = gradient_descent(rate)
        results[rate] = (final_w, losses)
        print(f"\\nGRADIENT DESCENT learning_rate={rate}")
        print(f"final_weight: {final_w:.6f}")
        print(f"initial_loss: {losses[0]:.6f}")
        print(f"final_loss: {losses[-1]:.10f}")

    plt.figure(figsize=(8, 5))
    for rate, (_, losses) in results.items():
        plt.plot(range(len(losses)), losses, label=f"learning rate = {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Loss J(w)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
    plt.close()

    with (OUT / "study_data.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["day", "study_hours", "quiz_marks"])
        for day, (hours, marks) in enumerate(zip(study_hours, quiz_marks), start=1):
            writer.writerow([day, hours, marks])

    print(f"\\nSaved plot and dataset in: {OUT}")

if __name__ == "__main__":
    main()
