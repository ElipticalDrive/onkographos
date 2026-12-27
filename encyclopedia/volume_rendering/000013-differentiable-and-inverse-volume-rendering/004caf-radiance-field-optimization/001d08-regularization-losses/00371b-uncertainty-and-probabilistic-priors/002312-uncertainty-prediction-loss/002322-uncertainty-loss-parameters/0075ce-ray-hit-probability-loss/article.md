# Ray Hit Probability Loss

Also called: Binary Cross-Entropy Ray Hit Loss, Entropy-based Loss for Dipole Sums, Ray Hit Entropy Loss, Ray Hit Loss

## Overview
The Ray Hit Probability Loss supervises differentiable density field (DDF) models by enforcing that predicted ray hit probabilities match ground truth hits [S2]. It operates on the discrete probability mass function of ray intersections, using entropy to regularize the spatial concentration of the predicted surface toward peaked, unimodal distributions [S1]. It builds on [Uncertainty Loss Parameters](2965-uncertainty-loss-parameters.md) and differs from the [Heteroscedastic Gaussian and Asinh Composite Loss](16858-heteroscedastic-gaussian-and-asinh-composite-loss.md) by focusing on hit distribution entropy rather than heteroscedastic uncertainty modeling [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of rays with origins $o$ and directions $v$ [S1]. For each ray, a discrete set of $f$ sample points along the ray [S1]. At each sample point $j$, the model provides an absorption coefficient $\sigma_j$ and a step size $\Delta_j$ [S1]. Ground truth ray hit indicators $\sigma_{GT}$ are available for the binary cross-entropy variant [S2].
*   **Output:** A scalar loss value $\mathcal{L}_{\text{entropy}}$ for the entropy variant, or $\mathcal{L}_{\sigma}$ for the binary cross-entropy variant, used for gradient-based optimization [S1, S2].

**Data Structures:**
*   **Ray Samples:** An array of size $f$ containing $\sigma_j$ and $\Delta_j$ for $j=1 \dots f$ [S1].
*   **Hit Probability Vector:** A vector $P$ of size $f$ where $P[j]$ stores the computed probability $p_j$ [S1].

**Steps:**
1.  **Compute Hit Probabilities:** For each ray, calculate the probability $p_j$ that the first interaction occurs at sample $j$ [S1]:
    $$p_j \triangleq \exp\left(-\sum_{i=1}^j \sigma_i \Delta_i\right) (1 - \exp(\sigma_j \Delta_j))$$
    where $\sigma_i$ is the absorption coefficient and $\Delta_i$ is the distance between sample $i-1$ and $i$ [S1].
2.  **Compute Shannon Entropy:** Calculate the entropy $H(o, v)$ of the probability vector $P = [p_1, \dots, p_f]$ [S1]:
    $$H(o, v) \triangleq -\sum_{j=1}^f p_j \log p_j$$
    This metric favors peaked, unimodal distributions, encouraging the model to predict a sharp, localized surface intersection [S1].
3.  **Accumulate Loss:** Sum the entropies over all rays in the batch to form the total loss term $\mathcal{L}_{\text{entropy}}$ [S1].

**Binary Cross-Entropy Variant (NeuralODF):**
In the NeuralODF context, the loss is defined as a binary cross-entropy between predicted ray hit probabilities $\sigma$ and ground truth ray hits $\sigma_{GT}$ [S2]:
$$\mathcal{L}_{\sigma} = \text{BCE}(\sigma, \sigma_{GT})$$
This variant is used to supervise the DDF model's ray hit predictions directly [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_hit_probability_loss(sigma, delta, use_bce=False, sigma_gt=None):
    """
    Computes the Ray Hit Probability Loss.
    
    Args:
        sigma: List of lists of shape (num_rays, num_samples), absorption coefficients.
        delta: List of lists of shape (num_rays, num_samples), step sizes.
        use_bce: Boolean, if True uses Binary Cross-Entropy variant.
        sigma_gt: List of lists of shape (num_rays, num_samples), ground truth hits (required if use_bce=True).
        
    Returns:
        loss: Float scalar.
    """
    if use_bce:
        if sigma_gt is None:
            raise ValueError("sigma_gt required for BCE loss")
        total = 0.0
        for r in range(len(sigma)):
            for j in range(len(sigma[r])):
                p_pred = sigma[r][j]
                p_true = sigma_gt[r][j]
                # Guard against log(0) [G]
                p_pred = max(p_pred, 1e-8)
                p_pred_1 = max(1.0 - p_pred, 1e-8)
                total += -(p_true * math.log(p_pred) + (1 - p_true) * math.log(p_pred_1))
        return total

    # Standard Entropy-based Loss
    total_entropy = 0.0
    num_rays = len(sigma)
    num_samples = len(sigma[0])
    
    for r in range(num_rays):
        cumsum = 0.0
        for j in range(num_samples):
            # 1. Compute cumulative transmittance per [S1] Eq 51
            cumsum += sigma[r][j] * delta[r][j]
            transmittance = math.exp(-cumsum)
            
            # 2. Compute absorption at each step
            absorption = 1.0 - math.exp(sigma[r][j] * delta[r][j])
            
            # 3. Compute hit probabilities p_j
            p = transmittance * absorption
            
            # 4. Accumulate entropy for this ray
            p_clamped = max(p, 1e-8)
            total_entropy -= p * math.log(p_clamped)
        
    return total_entropy
```

**Parameters:**
*   $f$: Number of samples per ray. Not given in the sources. [G]
*   $\sigma_j$: Absorption coefficient. Not given in the sources. [G]
*   $\Delta_j$: Step size. Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Precision:** When $p_j$ approaches 0, $\log p_j$ becomes numerically unstable. Clamping $p_j$ to a small positive value (e.g., $10^{-8}$) is required [G].
*   **Boundaries:** The formula assumes a discrete quadrature approximation of the free-flight distribution [S1].

## Subtopics

### NeuralODF
A method for predicting ray hit and DDF, restricted to input on the unit sphere for fair comparison [S2]. It predicts ray hit from the final layer to result in higher accuracy [S2]. It uses the Binary Cross-Entropy Ray Hit Loss variant [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** The method encourages sharp, unimodal surface predictions by minimizing entropy [S1]. It is effective for supervising DDF models [S2].
*   **Limitations:** The approach relies on accurate discretization of the ray [S1]. The BCE variant requires ground truth ray hit labels [S2].
*   **When to use:** The method is suitable when optimizing for precise surface location in differentiable volume rendering, particularly with DDF models [S2].
*   **When not to use:** Not given in the sources. [G]

## Background
The entropy-based formulation is detailed in "3D Reconstruction with Fast Dipole Sums" [S1], where it is used to regularize the free-flight distribution. The binary cross-entropy variant is employed in "FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions" [S2] for the NeuralODF model.

## Sources
[S1] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
[S2] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
