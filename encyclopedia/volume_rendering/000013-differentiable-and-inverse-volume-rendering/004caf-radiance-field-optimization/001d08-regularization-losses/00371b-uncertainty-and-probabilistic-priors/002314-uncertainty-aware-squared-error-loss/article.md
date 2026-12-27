# Uncertainty-aware Squared Error Loss

Also called: Heteroscedastic Gaussian Loss, Squared Error Loss, Uncertainty-Aware Loss Functions, Uncertainty-weighted MSE

## Overview
Uncertainty-aware Squared Error Loss is a training objective for differentiable volume rendering that models photometric observations as Gaussian random variables, where the variance represents aleatoric uncertainty [S2]. It downweights unreliable or noisy observations during optimization by dynamically adjusting the contribution of each pixel or sample point based on the model's predicted confidence [S1]. It sets itself apart from standard squared error losses by explicitly learning per-pixel or per-sample uncertainty parameters to mitigate the influence of noise and artifacts, rather than treating all errors equally [S1].

## How it works
The method treats the rendered pixel value or sample point color as a realization of a Gaussian distribution centered on the ground truth, with a learnable variance parameter representing uncertainty [S2]. Two primary formulations exist in the literature, differing in how uncertainty is applied (per-ray vs. per-sample) and the specific loss function structure (NLL-based vs. max-based) [S1, S2].

### Inputs and Outputs
*   **Inputs:**
    *   $N$: Number of sample points per ray in [S1], or total number of pixels in [S2].
    *   $I_{pred}^i$ or $\hat{C}(r)$: Predicted/rendered pixel value or ray color [S1, S2].
    *   $I_{gt}^i$ or $C(r)$: Ground truth pixel value or ray color [S1, S2].
    *   $\beta_i$ or $\delta_{c_i}$: Predicted uncertainty parameters (variance or scale) for pixel/sample $i$ [S1, S2].
    *   $\mathcal{R}$: Set of rays [S1].
    *   $c_i$: Query coordinates for sample point $i$ on ray $r$ [S1].
*   **Outputs:**
    *   Scalar loss value $L$ [S1, S2].
    *   Gradients for scene parameters and uncertainty parameters [G].

### Data Structures
*   **Uncertainty Map:** A tensor of the same spatial resolution as the rendered image (or depth/feature map), storing the predicted uncertainty $\beta_i$ or $\delta_{c_i}$ for each pixel/sample [S1, S2]. These are learnable parameters initialized to small positive values [G].

### Numbered Steps
1.  Render the scene to obtain predicted pixel values or ray colors.
2.  Compute the squared error between predictions and ground truth values.
3.  Query or compute the predicted uncertainty parameters for each sample or pixel.
4.  Apply the chosen formulation (NLL-based or max-based) to compute the loss and regularization terms.
5.  Backpropagate the combined loss to update scene parameters and uncertainty parameters jointly [G].

### Formulas
#### Formulation 1: Negative Log-Likelihood (NLL) based [S2]
This formulation derives the loss from the negative log-likelihood of a Gaussian distribution [S2]. It is used in contexts involving physical imaging models or specific photometric constraints [S2].

$$L_{rgb} = \frac{1}{N} \sum_{i=1}^{N} \left( \frac{(I_{pred}^i - I_{gt}^i)^2}{2\beta_i^2} + \log \beta_i \right)$$

Where:
*   $I_{pred}^i$ is the rendered pixel value (e.g., from NeRF or a physical imaging model) [S2].
*   $I_{gt}^i$ is the ground truth pixel value [S2].
*   $\beta_i$ is the per-pixel uncertainty parameter [S2].
*   The term $\frac{1}{2\beta_i^2}$ acts as a dynamic weight, reducing the impact of pixels with high uncertainty [S2].
*   The term $\log \beta_i$ regularizes the uncertainty, preventing it from collapsing to zero or diverging excessively [S2].

#### Formulation 2: Max-based Squared Error [S1]
This formulation uses a max-based penalty that compares the squared error against the predicted uncertainty [S1]. It is designed to punish the uncertainty parameter $\delta$ less than the squared error itself, encouraging $\delta$ to grow with the error [S1].

$$\mathcal{L}_{SE} = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(E(r) - \delta_{c_i}, 0)$$

Where:
*   $E(r) = ||\hat{C}(r) - C(r)||_2^2$ is the squared error of ray $r$ [S1].
*   $\hat{C}(r)$ is the rendered color for ray $r$ [S1].
*   $C(r)$ is the ground truth color for ray $r$ [S1].
*   $\delta_{c_i}$ is the predicted uncertainty for query coordinates $c_i$ [S1].

To prevent $\delta_{c_i}$ from blowing up, an auxiliary regularization loss is added:

$$\mathcal{L}_0 = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(\delta_{c_i}, 0)$$

The sources indicate the total loss combines these terms, but the exact weighting formula is not given in the sources.

### Parameters
*   **$\lambda$ (Regularization weight):** The weight for the $\mathcal{L}_0$ regularization term in the max-based formulation. Not given in the sources. [G] Default to 1.0 if not specified.
*   **Initialization:** Uncertainty parameters should be initialized to small positive values to ensure stable gradients. [G] Standard initialization for variance-like parameters is recommended.

### Edge Cases and Pitfalls
*   **Division by Zero:** In the NLL formulation, if $\beta_i$ approaches zero, the loss term $\frac{1}{\beta_i^2}$ explodes. A small epsilon ($10^{-8}$) should be added to $\beta_i$ before division. [G]
*   **Uncertainty Divergence:** Without regularization (like $\mathcal{L}_0$ or the $\log \beta_i$ term), uncertainty parameters may diverge to infinity or collapse to zero, leading to trivial solutions. [S1, S2]
*   **Degenerate Input:** If ground truth pixels are missing or invalid, they should be masked out before computing the loss. [G]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def uncertainty_aware_squared_error_loss(rendered_pixels, ground_truth_pixels, uncertainty_params, method='nll'):
    """
    Computes the uncertainty-aware squared error loss.
    
    Args:
        rendered_pixels: Array of predicted pixel values.
        ground_truth_pixels: Array of ground truth pixel values.
        uncertainty_params: Array of predicted uncertainty values (beta or delta).
        method: 'nll' for Gaussian NLL loss [S2], 'max' for max-based loss [S1].
        
    Returns:
        Scalar loss value.
    """
    # Compute squared error element-wise
    squared_error = (rendered_pixels - ground_truth_pixels) ** 2
    
    if method == 'nll':
        # Formulation 1: NLL-based [S2]
        # L = 1/N * sum( (error^2) / (2 * beta^2) + log(beta) )
        beta = uncertainty_params
        # Add small epsilon to avoid division by zero or log(0) [G]
        beta = beta + 1e-8
        
        loss_term_1 = squared_error / (2.0 * beta ** 2)
        loss_term_2 = np.log(beta)  # Element-wise log [G]
        
        # Compute mean over all elements
        n_elements = squared_error.size
        loss = np.sum(loss_term_1) / n_elements + np.sum(loss_term_2) / n_elements
        
    elif method == 'max':
        # Formulation 2: Max-based [S1]
        # L_SE = sum(max(E(r) - delta, 0))
        # L_0 = sum(max(delta, 0))
        # L_total = L_SE + lambda * L_0
        
        delta = uncertainty_params
        E = squared_error
        
        # Max-based loss: sum over all samples
        loss_se = sum(max(e - d, 0.0) for e, d in zip(E.flatten(), delta.flatten()))
        
        # Regularization loss to prevent delta from blowing up
        loss_0 = sum(max(d, 0.0) for d in delta.flatten())
        
        # Weighting factor lambda [G]
        lambda_reg = 1.0
        loss = loss_se + lambda_reg * loss_0
        
    else:
        raise ValueError("Unknown method")
        
    return loss
```

## Subtopics

### [Pixelwise Uncertainty Weighting](12897-pixelwise-uncertainty-weighting.md)
Pixelwise Uncertainty Weighting is a training technique that uses rendered uncertainties to weight the regression loss, encouraging the network to memorize well-rendered regions and ignore uncertain or noisy regions. It sets itself apart from standard squared error losses by dynamically adjusting the contribution of each pixel based on the model's confidence, thereby mitigating the influence of noise and artifacts.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of pixels or samples. The additional computation is minimal, involving element-wise operations and a log function. [G]
*   **Memory Complexity:** $O(N)$ to store the uncertainty parameters. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Strengths:** Robust to noise and outliers; adapts to varying levels of uncertainty across the scene; improves reconstruction quality in complex lighting or noisy regions. [G]
*   **Limitations:** Requires learning additional parameters (uncertainty); may converge slower if uncertainty initialization is poor; sensitive to the choice of regularization weight. [G]
*   **When to use:** When the training data contains significant noise, artifacts, or illumination inconsistencies. [G]
*   **When not to use:** When the data is clean and uniform, as the added complexity may not provide significant benefits. [G]

## Background
The max-based formulation originates from Recursive-NeRF [S1], while the NLL-based formulation appears in shading and geometric constraint NeRFs for DSM reconstruction [S2]. The NLL approach explicitly models photometric observations with a Gaussian distribution where the variance represents aleatoric uncertainty [S2].

## Sources
[S1] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S2] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
