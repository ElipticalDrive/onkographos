# Uncertainty-aware Squared Error Loss

Also called: Heteroscedastic Gaussian Loss, Squared Error Loss, Uncertainty-Aware Loss Functions, Uncertainty-weighted MSE

## Overview
Uncertainty-aware Squared Error Loss functions model photometric observations as random variables with Gaussian distributions, where the variance represents aleatoric uncertainty [S2]. This approach downweights unreliable or noisy observations during optimization by incorporating the predicted variance into the loss calculation [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered pixel values ($I_p$), ground truth pixel values ($I_{gt}$), predicted per-pixel or per-sample uncertainty ($\beta$ or $\delta$), and the number of samples/pixels ($N$) [S1, S2].
*   **Outputs:** A scalar loss value used for gradient-based optimization [G].

**Data Structures:**
*   **Uncertainty Map:** A tensor storing the predicted uncertainty parameter ($\beta_i$ or $\delta_{c_i}$) for each pixel $i$ or sample point $c_i$ [S1, S2].
*   **Image Tensors:** $I_p$ and $I_{gt}$ are typically 3-channel (RGB) tensors [G].

**Formulas:**
Two primary formulations are cited in the literature, differing in how uncertainty is applied and regularized [S1, S2].

1.  **Gaussian Negative Log-Likelihood (NLL) Formulation:**
    This formulation treats the observation error as a Gaussian distribution with mean equal to the prediction and variance $\beta_i^2$ [S2]. The loss is the negative log-likelihood of the fitting error between the rendered image and the ground truth [S2].

    $$L_{rgb1} = \frac{1}{N} \sum_{i=1}^{N} \left( \frac{(I_{p1}^i - I_{gt}^i)^2}{2\beta_i^2} + \log \beta_i \right)$$

    Where:
    *   $N$ is the total number of pixels [S2].
    *   $I_{p1}^i$ is the NeRF-rendered pixel value [S2].
    *   $I_{gt}^i$ is the ground truth pixel value [S2].
    *   $\beta_i$ is the predicted uncertainty (standard deviation) for pixel $i$ [S2].

2.  **Max-Error Regularization Formulation:**
    This formulation penalizes the uncertainty prediction $\delta$ only when it is smaller than the actual squared error, encouraging the model to predict high uncertainty for large errors [S1].

    $$\mathcal{L}_{SE} = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(E(r) - \delta_{c_i}, 0)$$

    Where:
    *   $\mathcal{R}$ is the set of rays [S1].
    *   $N$ is the number of sample points per ray [S1].
    *   $E(r) = \|\hat{C}(r) - C(r)\|_2^2$ is the squared error of ray $r$, where $\hat{C}(r)$ is the rendered color and $C(r)$ is the ground truth color [S1].
    *   $c_i$ is the $i$-th sample point on ray $r$ [S1].
    *   $\delta_{c_i}$ is the predicted uncertainty for query coordinates $c_i$ [S1].

**Regularization:**
To prevent the predicted uncertainty from blowing up, a regularization term $\mathcal{L}_0$ is added [S1]. This term encourages the uncertainty $\delta_i$ to be close to zero [S1]:

$$\mathcal{L}_0 = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(\delta_{c_i}, 0)$$

The total loss is a weighted sum of the primary uncertainty-aware loss and the regularization term [S1].

**Pseudocode:**
The following Python-like pseudocode implements the Gaussian NLL formulation.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_nll_loss(rendered, ground_truth, uncertainty):
    # rendered, ground_truth, uncertainty are arrays of shape (N,) or broadcastable
    # [G] Standard practice to add epsilon for numerical stability
    eps = 1e-6
    diff = rendered - ground_truth
    squared_diff = diff * diff
    var = uncertainty * uncertainty + eps
    term1 = squared_diff / (2.0 * var)
    term2 = math.log(uncertainty + eps)
    return sum(term1 + term2) / len(rendered)
```

**Parameters:**
*   **Epsilon:** A small constant (e.g., $10^{-6}$) added to uncertainty to prevent numerical instability during division and logarithm operations [G].

**Edge Cases and Pitfalls:**
*   **Zero Uncertainty:** If $\beta_i$ or $\delta_{c_i}$ is predicted as zero, division by zero or $\log(0)$ occurs. Epsilon regularization is required [G].
*   **Uncertainty Blowing Up:** Without the $\mathcal{L}_0$ regularization term (in the max-error formulation) or the $\log \beta_i$ term (in the NLL formulation), the model may predict infinite uncertainty to minimize the loss [S1, S2].
*   **Degenerate Input:** If ground truth and rendered images are identical, the loss is minimized, but the uncertainty term $\log \beta_i$ still encourages $\beta_i$ to be small, which is consistent with high confidence [S2].

## Subtopics

### [Pixelwise Uncertainty Weighting](12897-pixelwise-uncertainty-weighting.md)
Pixelwise Uncertainty Weighting is a training technique that uses rendered uncertainties to weight the regression loss, encouraging the network to memorize well-rendered regions and ignore uncertain or noisy regions. It sets itself apart from standard squared error losses by dynamically adjusting the contribution of each pixel based on the model's confidence, thereby mitigating the influence of noise and artifacts.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of pixels or samples. The computation involves element-wise operations and a sum [G].
*   **Memory Complexity:** $O(N)$ to store the uncertainty map and intermediate tensors [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Scaling:** Scales linearly with the number of pixels [G].
*   **Strengths:** Robust to noise and outliers; adapts to varying levels of uncertainty across the scene; improves reconstruction accuracy in complex lighting or noisy regions [S2].
*   **Limitations:** Requires the network to predict uncertainty, increasing model complexity; sensitive to the initialization of uncertainty parameters; may require careful tuning of regularization weights [S1, S2].
*   **When to Use:** When training data contains noise, artifacts, or illumination inconsistencies; when robustness to outliers is critical [S2].
*   **When Not to Use:** When computational resources are extremely limited and the overhead of predicting uncertainty is prohibitive; when the data is clean and uniform, as standard MSE may be sufficient and simpler [G].

## Background
The concept of modeling observations with Gaussian distributions and using variance for loss weighting originates from probabilistic machine learning [G]. In the context of Neural Radiance Fields (NeRF), this approach has been adapted to handle aleatoric uncertainty in photometric observations [S1, S2]. The specific formulations cited here appear in recent works on NeRF optimization, particularly those addressing illumination inconsistency and geometric distortion in satellite imagery [S2] and dynamic scenes [S1]. The Gaussian NLL formulation is a direct application of maximum likelihood estimation under Gaussian noise assumptions [S2].

## Sources
[S1] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S2] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
