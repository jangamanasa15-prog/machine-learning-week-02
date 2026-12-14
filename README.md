# Week 02 – Study-time Statistics

## Project overview
A small, reproducible Python practical for Mathematics & Statistics for Machine Learning. It calculates descriptive statistics for eight daily study-hour observations, vector operations, paired-data covariance/correlation, outlier sensitivity, and gradient descent with two learning rates.

## Folder contents
- `study_time_analysis.py` – complete runnable analysis.
- `outputs/study_data.csv` – the eight paired observations.
- `outputs/run_output.txt` – captured output from the script.
- `outputs/loss_vs_iteration.png` – loss against iteration for learning rates 0.01 and 0.1.

## Requirements
- Python 3.9+
- NumPy
- Matplotlib

Install dependencies:
```bash
python -m pip install numpy matplotlib
```

Run from this folder:
```bash
python study_time_analysis.py
```

## Data and provenance
The eight study-hour and quiz-mark pairs are self-created synthetic example data, based on the sample values in the assignment clarification. No external dataset or file is used.

## Calculation notes
- Mean and median are computed over the eight study-hour values.
- Population variance and standard deviation use `ddof=0` (divide by N).
- Sample variance and standard deviation use `ddof=1` (divide by N−1).
- Dot product uses vectors `[1, 2, 3]` and `[4, 5, 6]`.
- Covariance is the sample covariance (`ddof=1`); correlation is Pearson's correlation coefficient.
- Gradient descent minimizes `J(w) = (w - 3)^2`, starting at `w=0`, for 100 iterations. The gradient is `2(w-3)`. Both learning rates use the same starting point and objective.

## Key observations
1. The study-hours/quiz-marks correlation is positive in this synthetic sample. This describes association only; it does not establish that study time causes higher marks.
2. Replacing the final study-hour value `5.0` with `25.0` increases the mean and variance substantially, while the median changes much less. This demonstrates the sensitivity of mean/variance to an extreme outlier.
3. The learning rate `0.1` reduces loss faster than `0.01` for this objective and initialization. A learning rate that is too large can overshoot or diverge on other objectives.
4. The constant vector has zero standard deviation, so correlation involving it is undefined; the script handles this case without dividing by zero.

## Walkthrough reproduction
The assignment says the Sheet 3 walkthrough uses inputs written in that sheet. Those exact Sheet 3 inputs were not included with the task text supplied here. This folder therefore contains the independent task implementation with the explicitly provided sample paired data. Replace the arrays near the top of the script with the Sheet 3 values to reproduce that walkthrough exactly.
