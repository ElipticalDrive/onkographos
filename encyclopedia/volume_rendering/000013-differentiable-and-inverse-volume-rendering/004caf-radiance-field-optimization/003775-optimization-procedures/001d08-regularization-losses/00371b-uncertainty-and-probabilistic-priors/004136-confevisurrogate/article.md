# ConfEviSurrogate

Also called: Conformal CNN Surrogate with Normal Inverse-Gamma Head

## Overview
ConfEviSurrogate addresses the lack of calibrated uncertainty bounds in Convolutional Neural Network (CNN) surrogates for scientific simulations [S1, unofficial]. It replaces the standard output layer with a four-parameter Normal Inverse-Gamma head to separate aleatoric and epistemic uncertainty in a single forward pass, followed by a conformal prediction calibration step to provide finite-sample coverage guarantees for prediction intervals [S1, unofficial]. Unlike its siblings, which often rely on stochastic sampling (e.g., Monte Carlo Dropout) or ensemble averaging, ConfEviSurrogate provides deterministic, calibrated uncertainty estimates with significantly lower inference latency [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A spatial domain (e.g., 3D grid) representing the simulation state or parameters.
*   **Output:** For each voxel, a Normal Inverse-Gamma distribution parameterized by four values: mean $\mu$, precision scaling $\lambda$, shape $\alpha$, and scale $\beta$. These parameters define the predictive distribution for the target variable.

**Data Structures:**
The model architecture consists of a CNN backbone followed by a specific head.
*   **CNN Backbone:** Generates feature maps for the full volume.
*   **NIG Head:** A final layer (or set of layers) that outputs four channels corresponding to $\mu, \lambda, \alpha, \beta$ for each voxel.
    *   $\mu \in \mathbb{R}$
    *   $\lambda > 0$
    *   $\alpha > 0$
    *   $\beta > 0$

**Algorithm Steps:**
1.  **Forward Pass:** Pass the input volume through the CNN backbone to extract features.
2.  **Parameter Prediction:** Apply the NIG head to the features to predict the four parameters $(\mu, \lambda, \alpha, \beta)$ for every voxel in the volume [S1, unofficial].
3.  **Uncertainty Quantification:** The predictive distribution for a new observation $y$ given input $x$ is a Student's t-distribution derived from the NIG parameters. The mean is $\mu$, and the variance is $\frac{\beta(1+\lambda)}{\alpha\lambda}$ [S1, unofficial].
4.  **Conformal Calibration:**
    *   Maintain a held-out calibration set of inputs and true outputs.
    *   Compute non-conformity scores (e.g., absolute residuals) for the calibration set using the model's predicted intervals.
    *   Determine the quantile of the non-conformity scores corresponding to the desired coverage level (e.g., 95%).
    *   Adjust the prediction intervals by adding this quantile offset to ensure finite-sample coverage guarantees [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conf_evi_surrogate_forward(input_volume, model):
    """
    Performs a forward pass to get NIG parameters.
    input_volume: Tensor of shape (B, C, H, W, D)
    model: CNN with NIG head
    Returns: mu, lambda, alpha, beta tensors of shape (B, 1, H, W, D)
    """
    features = model.backbone(input_volume)
    # The head outputs 4 channels: mu, log(lambda), alpha, beta
    # Note: lambda, alpha, beta must be positive; often predicted via softplus or exp
    raw_output = model.head(features)
    mu = raw_output[:, 0:1, :, :, :]
    lambda_param = softplus(raw_output[:, 1:2, :, :, :]) + epsilon
    alpha = softplus(raw_output[:, 2:3, :, :, :]) + epsilon
    beta = softplus(raw_output[:, 3:4, :, :, :]) + epsilon
    return mu, lambda_param, alpha, beta

def conformal_calibrate(model, calibration_set_X, calibration_set_y, coverage_level=0.95):
    """
    Computes the adjustment needed for prediction intervals.
    calibration_set_X: Tensor of calibration inputs
    calibration_set_y: Tensor of calibration targets
    coverage_level: Desired coverage probability
    Returns: adjustment_value (scalar)
    """
    mu, lambda_p, alpha, beta = conf_evi_surrogate_forward(calibration_set_X, model)
    
    # Calculate predicted variance for calibration points
    # Variance of Student's t from NIG(mu, lambda, alpha, beta) is beta*(1+lambda)/(alpha*lambda)
    pred_var = (beta * (1 + lambda_p)) / (alpha * lambda_p)
    pred_std = sqrt(pred_var)
    
    # Compute non-conformity scores (absolute residuals)
    # Note: In practice, intervals might be scaled by a factor derived from the t-distribution quantile
    # For simplicity, using residual as score for calibration
    residuals = abs(calibration_set_y - mu)
    
    # Calculate the quantile of the scores
    n = len(residuals)
    quantile_index = ceil((coverage_level + 1/n) * n) - 1
    quantile_index = min(quantile_index, n - 1)
    
    sorted_residuals = sort(residuals)
    adjustment_value = sorted_residuals[quantile_index]
    
    return adjustment_value

def get_calibrated_interval(mu, lambda_p, alpha, beta, adjustment_value):
    """
    Returns the calibrated prediction interval.
    """
    # Base interval width from NIG predictive distribution
    # Assuming 95% interval for Student's t, we use a constant factor or t-quantile
    # Here we assume the adjustment is added to the half-width
    base_std = sqrt((beta * (1 + lambda_p)) / (alpha * lambda_p))
    # Simplified: Interval = mu +/- (base_std * t_quantile + adjustment)
    # The exact t-quantile depends on degrees of freedom (2*alpha)
    return mu - (base_std * t_quantile(alpha) + adjustment_value), \
           mu + (base_std * t_quantile(alpha) + adjustment_value)
```

**Parameters and Typical Values:**
*   **Coverage Level:** Typically 0.95 (95%) [S1, unofficial].
*   **Architecture:** CNN backbone suitable for 3D volumes (e.g., 3D ResNet or U-Net variant) [S1, unofficial].
*   **Head:** 4-channel output layer [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Data Scarcity:** Conformal calibration requires a held-out calibration set. This may be unavailable for data-scarce simulations [S1, unofficial].
*   **Full-Volume Prediction:** The CNN architecture generates full-volume predictions rather than point queries, which increases memory usage for large volumes [S1, unofficial].
*   **Precision:** Ensure $\lambda, \alpha, \beta$ are strictly positive to avoid numerical instability in variance calculation [G].

## Subtopics

### [Bayesian Inference Surrogate Framework](11307-bayesian-inference-surrogate-framework.md)
Shifts focus to inverse parameter estimation (characterizing inputs for a given output) using a Fisher Information Matrix prior. It builds on ConfEviSurrogate by addressing the inverse problem, whereas ConfEviSurrogate focuses on forward prediction uncertainty calibration.

## Operating characteristics
*   **Time Complexity:** Inference is fast. Uncertainty estimation takes 0.03–0.36 seconds per volume [S1, unofficial]. This is significantly faster than Monte Carlo Dropout (0.83–25.17 s) and deep ensembles (1.60–3.00 s) [S1, unofficial].
*   **Memory Complexity:** Requires storing four channels of output per voxel plus the calibration set. Full-volume generation increases memory footprint compared to point-query methods [S1, unofficial].
*   **Performance:** On datasets MPAS-Ocean (192 × 96 × 96), Nyx (256³), and CloverLeaf3D (64³), ConfEviSurrogate achieved the highest voxel-level correlation between predicted uncertainty and true error, outperforming Monte Carlo Dropout and deep ensembles [S1, unofficial].
*   **Strengths:** Provides calibrated uncertainty bounds with finite-sample guarantees; single forward pass; high correlation with true error; computationally efficient compared to stochastic methods.
*   **Limitations:** Requires a held-out calibration set; full-volume output may be memory-intensive; extension to higher-dimensional parameter spaces is an open challenge [S1, unofficial].

## Background
ConfEviSurrogate was introduced to address the lack of calibrated uncertainty in CNN surrogates for scientific volume data [S1, unofficial]. It combines a Normal Inverse-Gamma (NIG) distribution head with conformal prediction theory. The NIG head allows for the separation of aleatoric and epistemic uncertainty in a single forward pass [S1, unofficial]. The method was evaluated on three scientific simulation datasets: MPAS-Ocean, Nyx, and CloverLeaf3D [S1, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
