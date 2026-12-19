# Spherical Harmonics Regularization

Also called: SH coefficient masking, SH curriculum training, SH degree regularization

## Overview
Spherical Harmonics (SH) Regularization is a training strategy that restricts the maximum degree of Spherical Harmonics during early optimization to prevent high-frequency overfitting and improve coarse geometry reconstruction [S1, S2]. It stabilizes optimization in harsh input conditions by scheduling learning from diffuse reflectance (low-frequency SH) to view-direction-sensitive components (high-frequency SH) [S1]. Unlike [Bilateral Edge-Aware Constraint](16372-bilateral-edge-aware-constraint.md) which operates on geometric gradients, or [Appearance Regularization](21795-appearance-regularization.md) which targets feature space statistics, this method explicitly controls the frequency bandwidth of the radiance representation [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Current training epoch $t$, SH coefficients $\mathbf{c}_{l,m}$ for each voxel, and the maximum allowed degree schedule $l_{\max}(t)$ [S1, S2].
*   **Output:** Masked SH coefficients or a boolean mask indicating which coefficients are active for the current step [S1, S2].

**Data Structures:**
*   **SH Coefficients:** Stored per voxel as a tensor of shape $(N, (D+1)^2, 3)$, where $N$ is the number of voxels, $D$ is the maximum SH degree (typically 2 or 3 for Plenoxels), and 3 represents RGB channels [G]. The coefficients are indexed by degree $l \in [0, D]$ and order $m \in [-l, l]$ [G].
*   **Mask:** A boolean tensor of shape $(N, (D+1)^2, 3)$ or a scalar mask applied to all channels, indicating which $(l, m)$ pairs are active [S1, S2].

**Method Steps:**
1.  **Initialize Mask:** At the start of training ($t=0$), set the mask to allow only low-degree SH coefficients. [S1] specifies masking degrees 2 and 3, implying degrees 0 and 1 are active initially. [S2] describes a general curriculum starting from a low maximum degree.
2.  **Apply Masking:** During the forward pass, zero out or ignore gradients for SH coefficients with degree $l > l_{\max}(t)$, where $l_{\max}(t)$ is the maximum allowed degree at epoch $t$ [S1, S2]. In practice, this is implemented by setting the learning rate for high-degree coefficients to zero or masking the coefficients directly in the loss computation [G].
3.  **Schedule Update:** Gradually increase $l_{\max}(t)$ or decrease the masking rate as training progresses [S1, S2].
    *   **HDR-Plenoxels Schedule:** For the first 5 epochs, decrease the rate of SH masking by $1/5$ per epoch [S1]. After 5 epochs, update SH of all degrees with full rate (no masking) [S1].
    *   **F2Plenoxels Schedule:** Gradually increase the allowable SH degree following a curriculum schedule [S2]. The exact function is not specified in the sources, but the principle is a monotonic increase from low to high degrees [S2].
4.  **Loss Computation:** Compute the reconstruction loss $\mathcal{L}_{\text{recon}}$ using the masked radiance values [S1, S2]. The regularization is implicit in the constrained optimization space rather than an explicit penalty term [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sh_mask(epoch, total_epochs, max_degree, schedule_type="hdr_plenoxels"):
    """Returns a boolean mask for active SH degrees at a given epoch."""
    if schedule_type == "hdr_plenoxels":
        # HDR-Plenoxels: mask degrees 2 and 3 for first 5 epochs, decaying by 1/5 per epoch
        if epoch < 5:
            masking_rate = 1.0 - (epoch * 0.2)  # Decreases by 1/5 per epoch
            active_degrees = [0, 1]
        else:
            masking_rate = 0.0
            active_degrees = list(range(max_degree + 1))
    else:
        # F2Plenoxels: monotonic curriculum schedule (exact function not specified)
        progress = epoch / max(total_epochs, 1)
        active_degrees = [0, 1] if progress < 0.5 else list(range(max_degree + 1))
        masking_rate = 0.0
        
    mask = torch.zeros((max_degree + 1), dtype=torch.bool)
    mask[active_degrees] = True
    return mask, masking_rate

def apply_sh_masking(coefficients, mask, masking_rate):
    """Applies the SH mask to coefficients or gradients."""
    if masking_rate > 0:
        # Zero out high-degree coefficients or scale their gradients
        coefficients[:, ~mask, :] = 0.0
    return coefficients
```

**Formulas:**
The total loss remains:
$$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \sum_k \lambda_k \mathcal{L}_{\text{reg}, k} $$
where $\mathcal{L}_{\text{recon}}$ is computed using radiance $L(\mathbf{x}, \mathbf{d})$ derived from SH coefficients $\mathbf{c}$ masked by $M(t)$:
$$ L(\mathbf{x}, \mathbf{d}) = \sum_{l=0}^{l_{\max}(t)} \sum_{m=-l}^{l} c_{l,m}(\mathbf{x}) Y_{l,m}(\mathbf{d}) $$
where $Y_{l,m}$ are the spherical harmonic basis functions [S1].

**Parameters:**
*   **Early Epochs:** 5 epochs (specific to HDR-Plenoxels) [S1].
*   **Masking Rate Decay:** $1/5$ per epoch [S1].
*   **Initial Active Degrees:** 0 and 1 (diffuse), with degrees 2 and 3 masked [S1].
*   **Final Max Degree:** $D$ (e.g., 2 or 3 for Plenoxels) [S1].

**Edge Cases and Pitfalls:**
*   **Convergence Speed:** If the optimization speed of the white balance does not match that of the SH coefficients, ambiguity may arise in later steps [S1].
*   **High-Frequency Overfitting:** High-frequency SH can lead to inaccurate geometry reconstruction at the start of training, especially with sparse inputs [S2].
*   **Harsh Conditions:** This method is particularly effective for harsh input conditions (e.g., low light, high dynamic range) where standard optimization might diverge [S1].

## Subtopics

### SH Coefficient Masking
The specific implementation of zeroing out high-degree coefficients. Sets itself apart by being a direct coefficient-level constraint. Choose when using Plenoxels-like voxel representations with explicit SH encoding [S1].

### SH Curriculum Training
The broader scheduling strategy. Sets itself apart by focusing on the temporal progression of frequency bandwidth. Choose when using few-shot or sparse input scenarios to stabilize geometry [S2].

## Operating characteristics
*   **Time Complexity:** Negligible overhead, as masking is a simple boolean operation or learning rate adjustment applied during the forward pass [S2].
*   **Memory Complexity:** Memory overhead is negligible, as the mask or schedule can be computed on-the-fly or stored as a small scalar array [S2].
*   **Performance:** Significantly improves geometry accuracy and training stability, especially in few-shot or harsh conditions [S1, S2].
*   **Strengths:** Prevents high-frequency overfitting, stabilizes early optimization, improves coarse geometry [S1, S2].
*   **Limitations:** Requires careful scheduling to balance convergence speed and stability in harsh input conditions [S1].
*   **When to Use:** When training voxel-based radiance fields (e.g., Plenoxels) with sparse or challenging inputs [S1, S2].
*   **When Not to Use:** When using neural radiance fields (NeRF) without SH encoding, or when training is already stable with dense inputs [S2].

## Background
Originated in the context of voxel-based radiance fields, specifically HDR-Plenoxels [S1] and F2Plenoxels [S2]. Inspired by frequency regularization techniques in FreeNeRF (positional encoding) and FourieRF (Fourier coefficients) [S2]. Applied directly to SH coefficients in a voxel grid representation [S2]. Used to mitigate high-frequency overfitting and improve geometry accuracy in few-shot view synthesis [S2].

## Sources
[S1] HDR-Plenoxels: Self-Calibrating High Dynamic Range Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_23, fetched 2026-10-26
[S2] F2Plenoxels: fast voxel radiance fields without neural networks for few-shot view synthesis, https://doi.org/10.1007/s44443-026-00491-2, fetched 2026-10-26
