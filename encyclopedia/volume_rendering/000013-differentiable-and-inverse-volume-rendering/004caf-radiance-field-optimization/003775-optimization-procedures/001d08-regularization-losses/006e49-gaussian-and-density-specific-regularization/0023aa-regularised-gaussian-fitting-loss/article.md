# Regularised Gaussian Fitting Loss

Also called: L1+Regularization Loss for Gaussians, Regularised Loss Function for Gaussian Fitting

## Overview
The Regularised Gaussian Fitting Loss is a composite objective function used to optimize 3D Gaussian splats for volume rendering, balancing reconstruction accuracy with geometric priors on splat amplitude and extent [S1, unofficial]. It distinguishes itself from standard reconstruction-only losses by explicitly penalizing extreme parameter values to prevent degenerate splats, and it adopts L1 reconstruction error over MSE or Poisson deviance due to superior held-out PSNR performance on scientific volumetric data [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Predicted volume parameters (K splats, D dimensions), target volume data, learning rate $lr$, regularization weights $\lambda_a, \lambda_d, \lambda_b$, truncation threshold $\tau$, minimum variance floor $\sigma_{\min}$, and volume extent $S_i$ [S1, unofficial].
*   **Output:** A scalar loss value $L$ used for gradient-based optimization (e.g., Adam) [S1, unofficial].

**Data Structures**
*   **Splat Parameters:** For each splat $k \in \{1, \dots, K\}$ and dimension $i \in \{1, \dots, D\}$:
    *   $L_{k,ii}$: Diagonal covariance entry (softplus-activated parameter) [S1, unofficial].
    *   $a_k$: Splat amplitude (softplus-activated parameter) [S1, unofficial].
    *   $\mu_{k,i}$: Center coordinate along dimension $i$ [S1, unofficial].
    *   $r_{k,i}$: Effective radius along dimension $i$ [S1, unofficial].
*   **Volume Geometry:**
    *   $S_i$: Extent (size) of the volume along dimension $i$ [S1, unofficial].
    *   $\tau$: Truncation threshold for effective radius calculation [S1, unofficial].

**Formulas**
The total loss is defined as:
$$ L = L_{recon} + \lambda_a \sum_{k=1}^K |a_k| + \lambda_d \sum_{k=1}^K \sum_{i=1}^D |L_{k,ii} - \sigma_{\min}| + \lambda_b L_{boundary} $$
Where:
1.  **Reconstruction Loss ($L_{recon}$):** The L1 norm between the predicted volume and the target volume [S1, unofficial].
2.  **Amplitude Regularization:** Penalizes the magnitude of splat amplitudes $a_k$ [S1, unofficial].
3.  **Extent Regularization:** Penalizes deviation of diagonal covariance entries $L_{k,ii}$ from the minimum floor $\sigma_{\min}$ [S1, unofficial].
4.  **Boundary Term ($L_{boundary}$):** (Optional) Penalizes splats extending beyond the volume boundaries [S1, unofficial].
    $$ L_{boundary} = \sum_{k=1}^K \sum_{i=1}^D \left[ \max(0, r_{k,i} - \mu_{k,i})^2 + \max(0, r_{k,i} - (S_i - 1 - \mu_{k,i}))^2 \right] $$
    $$ r_{k,i} = \tau \sqrt{\sum_{j} L_{k,ij}} $$
    Note: The source specifies $L_{k,ii}$ in the extent penalty but $L_{k,ij}$ in the radius calculation [S1, unofficial]. Given the explicit context of diagonal covariance, $\sum_j L_{k,ij} = L_{k,ii}$, yielding $r_{k,i} = \tau \sqrt{L_{k,ii}}$ [G].

**Parameters**
*   $\lambda_a = 0.1 \times lr$ (Typical value: $10^{-3}$ when $lr=0.01$) [S1, unofficial].
*   $\lambda_d = 0.01 \times lr$ (Typical value: $10^{-4}$ when $lr=0.01$) [S1, unofficial].
*   $\lambda_b = 0$ (Disabled in reported benchmarks) [S1, unofficial].
*   $\sigma_{\min}$: Floor for softplus activation of covariance [S1, unofficial].
*   $lr$: Learning rate (Typical value: $0.01$) [S1, unofficial].
*   $\tau$: Truncation threshold (Not given in the sources.) [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def regularised_gaussian_fitting_loss(
    predicted_volume, 
    target_volume, 
    amplitudes,       # List/Array of K amplitudes a_k
    covariances_diag, # List/Array of (K, D) diagonal entries L_{k,ii}
    centers,          # List/Array of (K, D) centers mu_{k,i}
    volume_extents,   # List/Array of D extents S_i
    lr=0.01,
    tau=3.0,          # Not given in the sources.
    sigma_min=1e-6,   # Not given in the sources.
    lambda_b=0.0
):
    # 1. Reconstruction Loss (L1)
    # L_recon is the L1 reconstruction loss between predicted and target volumes [S1, unofficial]
    # Note: predicted_volume must be rendered from Gaussians to compare with target_volume.
    # The source does not specify the exact rendering step [G].
    n = len(predicted_volume)
    L_recon = sum(abs(p - t) for p, t in zip(predicted_volume, target_volume)) / n

    # 2. Amplitude Regularization
    # Sum of absolute amplitudes over K splats [S1, unofficial]
    L_amp = sum(abs(a) for a in amplitudes)

    # 3. Extent Regularization
    # Sum of absolute deviations of diagonal covariance entries from sigma_min [S1, unofficial]
    L_ext = sum(abs(L_kii - sigma_min) for row in covariances_diag for L_kii in row)

    # 4. Boundary Containment (Optional) [S1, unofficial]
    L_boundary = 0.0
    if lambda_b > 0:
        # r_{k,i} = tau * sqrt(sum_j L_{k,ij})
        # For diagonal covariance, sum_j L_{k,ij} = L_{k,ii}
        # Compute r_{k,i} for each splat k and dimension i
        r = [[tau * (covariances_diag[k][i]) ** 0.5 for i in range(len(volume_extents))] for k in range(len(amplitudes))]
        
        for k in range(len(amplitudes)):
            for i in range(len(volume_extents)):
                mu = centers[k][i]
                S = volume_extents[i]
                rk = r[k][i]
                # Lower boundary penalty
                term1 = max(0.0, rk - mu) ** 2
                # Upper boundary penalty
                term2 = max(0.0, rk - (S - 1 - mu)) ** 2
                L_boundary += term1 + term2

    # Combine losses [S1, unofficial]
    lambda_a = 0.1 * lr
    lambda_d = 0.01 * lr

    # Regularization terms are evaluated before the amplitude clamp a_max [S1, unofficial]
    total_loss = L_recon + lambda_a * L_amp + lambda_d * L_ext + lambda_b * L_boundary
    return total_loss
```

**Edge Cases and Pitfalls**
*   **Amplitude Clamp:** The regularization terms are evaluated *before* the amplitude clamp $a_{max}$ is applied, ensuring the weight does not grow with splat count $K$ [S1, unofficial].
*   **Loss Selection:** MSE is not recommended for training-PSNR in this context; L1 is preferred [S1, unofficial].
*   **Boundary Term:** The boundary term is disabled ($\lambda_b=0$) in all reported benchmarks, so its implementation is optional [S1, unofficial].

## Subtopics

### [Progressive Multi-Pass Fitting](3185-progressive-multi-pass-fitting.md)
Distributes a nominal splat budget across sequential passes, optimizing residuals left by frozen earlier passes. Chosen when improved SSIM on complex structures is needed over single-pass PSNR gains.

## Operating characteristics
*   **Time Complexity:** Linear in the number of splats $K$ and dimensions $D$ for the regularization terms [G]. The reconstruction loss depends on the rendering complexity (typically $O(K \cdot N)$ for $N$ pixels/voxels) [G].
*   **Memory Complexity:** Constant with respect to optimization state if using a fixed-pool relocation mechanism, as topology changes are avoided, preserving standard vectorized Adam benefits [S1, unofficial].
*   **Performance:** L1 reconstruction loss outperforms MSE on held-out PSNR for 11 of 17 tested volumes (gains of +0.20 to +7.78 dB) and never trails by more than 0.28 dB [S1, unofficial].
*   **Strengths:** Prevents degenerate splats via amplitude/extent regularization; robust reconstruction error metric [S1, unofficial].
*   **Limitations:** Requires careful tuning of $\lambda_a, \lambda_d$ relative to learning rate; boundary term is optional and not benchmarked [S1, unofficial].

## Background
The method is detailed in the Luxar paper [S1, unofficial]. It was developed to handle multidimensional scientific data where resolution limits and splat FWHM ratios (1.15–8.7) require a representation that is not resolution-limited at the small end [S1, unofficial]. The optimization uses standard PyTorch Adam with fused CUDA support [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
