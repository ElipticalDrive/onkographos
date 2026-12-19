# Split Conformal Prediction Calibration

Also called: Conformal Calibration, UA-NeRF Calibration

## Overview
Split Conformal Prediction Calibration provides provable, distribution-free per-ray coverage guarantees for uncertainty quantification in learned volume rendering models (such as Neural Radiance Fields) at any user-specified confidence level [S1, unofficial]. It differs from probabilistic classification methods by offering marginal coverage guarantees rather than point-wise probability estimates, ensuring that the true value falls within the predicted interval with frequency $1-\alpha$ over the joint distribution of scenes and rays [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained volume rendering model (e.g., NeRF) that outputs a predicted value $\hat{c}(r)$ and an uncertainty estimate $U_{total}(r)$ for each ray $r$ [S1, unofficial]. A calibration dataset $D_{cal}$ consisting of held-out scenes entirely excluded from training, with ground truth values $c_j$ [S1, unofficial].
*   **Output:** A conformal quantile $\hat{q}$ and a calibrated prediction interval $\hat{c} \pm \hat{q} \sqrt{U_{total}}$ [S1, unofficial]. Optionally, density values where uncertainty exceeds a threshold are zeroed for mesh extraction [S1, unofficial].

**Data Structures:**
*   **Calibration Set ($D_{cal}$):** A set of $n_{cal}$ rays $\{(r_j, c_j)\}_{j=1}^{n_{cal}}$ from held-out scenes [S1, unofficial].
*   **Non-Conformity Scores ($s_j$):** A scalar value for each calibration ray representing the normalized residual [S1, unofficial].
*   **Conformal Quantile ($\hat{q}$):** A scalar threshold derived from the sorted scores [S1, unofficial].

**Parameters:**
*   **Significance Level ($\alpha$):** The target error rate. Typical value: $0.10$ [S1, unofficial].
*   **Epsilon ($\varepsilon$):** A small constant to prevent division by zero. Typical value: $10^{-6}$ [S1, unofficial]. Stable range: $[10^{-8}, 10^{-4}]$ [S1, unofficial].
*   **Density Zeroing Threshold:** A multiplier for the quantile. Typical value: $1.5 \hat{q}$ [S1, unofficial].

**Steps:**
1.  **Construct Calibration Set:** Select scenes entirely excluded from the model's training set [S1, unofficial]. Do not use held-out views of the same scenes, as this violates exchangeability due to view-correlated residuals [S1, unofficial].
2.  **Compute Non-Conformity Scores:** For each ray $j$ in $D_{cal}$, calculate the score $s_j$ using the model's prediction $\hat{c}(r_j)$, ground truth $c_j$, and total uncertainty $U_{total}(r_j)$:
    $$ s_j = \frac{\|\hat{c}(r_j) - c_j\|}{\sqrt{U_{total}(r_j) + \varepsilon}} $$
    [S1, unofficial].
3.  **Calculate Conformal Quantile:** Sort the scores $s_j$ in ascending order [S1, unofficial]. Compute the quantile index $k = \lceil (n_{cal} + 1)(1 - \alpha) \rceil$ [S1, unofficial]. The quantile $\hat{q}$ is the $k$-th smallest score:
    $$ \hat{q} = \text{Quantile}_{k / n_{cal}} \{s_j\}_{j=1}^{n_{cal}} $$
    [S1, unofficial].
4.  **Apply Calibration:** For any test ray, the prediction interval is $\hat{c}(r) \pm \hat{q} \sqrt{U_{total}(r)}$ [S1, unofficial]. This interval provides marginal coverage $\ge 1 - \alpha$ [S1, unofficial].
5.  **Optional Post-Processing:** Prior to mesh extraction (e.g., Marching Cubes), zero density values where $U_{total}(r) > 1.5 \hat{q}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def split_conformal_calibration(model, calibration_data, alpha=0.10, epsilon=1e-6):
    """
    model: A callable that takes a ray and returns (prediction, uncertainty).
    calibration_data: List of tuples (ray, ground_truth_value).
    alpha: Significance level.
    epsilon: Numerical stability constant.
    Returns: conformal_quantile
    """
    n_cal = len(calibration_data)
    scores = []
    
    for ray, c_true in calibration_data:
        c_pred, u_total = model(ray)
        # Compute non-conformity score: s_j = ||c_pred - c_true|| / sqrt(u_total + epsilon)
        residual = np.linalg.norm(c_pred - c_true) if np.ndim(c_pred) > 0 else np.abs(c_pred - c_true)
        score = residual / np.sqrt(u_total + epsilon)
        scores.append(score)
        
    scores = np.array(scores)
    scores_sorted = np.sort(scores)
    
    # Calculate quantile index: k = ceil((n_cal + 1) * (1 - alpha))
    k = int(np.ceil((n_cal + 1) * (1 - alpha)))
    
    # Ensure index is within bounds (1-based to 0-based)
    if k > n_cal:
        k = n_cal
        
    q_hat = scores_sorted[k - 1]
    
    return q_hat

def apply_calibration(model, test_ray, q_hat, epsilon=1e-6, density_threshold_multiplier=1.5):
    """
    Returns calibrated prediction and boolean mask for density zeroing.
    """
    c_pred, u_total = model(test_ray)
    
    # Calibrated interval: c_pred +/- q_hat * sqrt(u_total)
    margin = q_hat * np.sqrt(u_total + epsilon)
    lower_bound = c_pred - margin
    upper_bound = c_pred + margin
    
    # Density zeroing condition: u_total > 1.5 * q_hat
    zero_density = u_total > (density_threshold_multiplier * q_hat)
    
    return lower_bound, upper_bound, zero_density
```

**Edge Cases and Pitfalls:**
*   **Exchangeability Violation:** Using held-out views of the same scene for calibration violates the exchangeability assumption because residuals are correlated within a scene [S1, unofficial].
*   **Marginal vs. Conditional Coverage:** The guarantee is marginal (over the joint distribution of plants and rays), not conditional for specific anatomical regions or individual plants [S1, unofficial]. Empirical conditional coverage may deviate from the target [S1, unofficial].
*   **Small Calibration Sets:** Conditional conformal methods require substantially larger per-region calibration sets, which are often unavailable in current benchmarks [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The calibration phase is $O(n_{cal} \log n_{cal})$ due to sorting the scores [G]. The inference phase is $O(1)$ per ray after calibration, requiring only the evaluation of the model and a simple arithmetic operation [G].
*   **Memory Complexity:** $O(n_{cal})$ to store the calibration scores [G].
*   **Performance:** In evaluations on plant phenotyping datasets (Pheno4D, ROSE-X, UA-Field), the method achieved 89.7% empirical coverage at the 90% nominal target, reducing Expected Calibration Error (ECE) from 0.143 to 0.041 [S1, unofficial].
*   **Strengths:** Distribution-free guarantees; does not require assumptions about the underlying data distribution; simple to implement [G].
*   **Limitations:** Only provides marginal coverage; requires a separate calibration dataset; performance depends on the quality of the base model's uncertainty estimates ($U_{total}$) [G].

## Background
The method originates from the field of conformal prediction, a framework for providing statistical guarantees on machine learning predictions [S1, unofficial]. It was applied to 3D plant reconstruction from sparse video frames using Neural Radiance Fields (NeRF) in the work "Uncertainty-Aware 3D Plant Reconstruction from Sparse Video Frames Using Neural Radiance Fields" [S1, unofficial]. The approach leverages Monte Carlo Dropout to decompose aleatoric and epistemic uncertainty, which are then used in the conformal calibration step [S1, unofficial].

## Sources
[S1] Uncertainty-Aware 3D Plant Reconstruction from Sparse Video Frames Using Neural Radiance Fields, https://doi.org/10.21203/rs.3.rs-9904108/v1, fetched 2026-10-26 (unofficial)
