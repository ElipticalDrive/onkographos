# Spatio-spectral Pruning Score
## Overview
The Spatio-spectral Pruning Score (SPS) is an importance ranking mechanism for 3D Gaussian primitives that incorporates spectral (frequency) information to enable stable pruning during optimization [S1, unofficial]. It measures the importance of a Gaussian primitive in both spatial and spectral domains, preventing the removal of primitives essential for sharp structures [S1, unofficial]. Unlike methods relying solely on spatial gradients, SPS balances spatial and frequency contributions to maintain reconstruction quality while reducing primitive count [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The current set of 3D Gaussian primitives $\{G_i\}$, where each $G_i$ has parameters $\mathbf{p}_i, \mathbf{s}_i, \mathbf{q}_i, \alpha_i, \mathbf{c}_i$ [Parent]. The rendered image or feature map $I_G$ derived from these Gaussians via differentiable rasterization [G].
*   **Output:** A scalar Spatio-spectral Pruning Score $\tilde{U}_i^*$ for each Gaussian $i$, used to rank and prune primitives below a threshold [S1, unofficial].

**Data Structures:**
*   **Gaussian Primitive $G_i$:** Standard 3DGS representation [Parent].
*   **Rendered Image/Feature Map $I_G$:** The output of the differentiable rasterizer for the current training step [G].
*   **Score $\tilde{U}_i^*$:** A float value representing the importance of $G_i$ [S1, unofficial].

**Parameters:**
*   $\lambda_s$: Weighting coefficient for the spatial-domain gradient term [S1, unofficial].
*   $\lambda_f$: Weighting coefficient for the frequency-domain gradient term [S1, unofficial].
*   Typical values: Not given in the sources.

**Algorithm:**
1.  **Compute Spatial Gradient:** Calculate the gradient of the rendered image $I_G$ with respect to the parameters of Gaussian $i$, denoted as $\nabla_{g_i} I_G$ [S1, unofficial].
2.  **Compute Spectral Gradient:** Apply a Fast Fourier Transform (FFT) to the rendered image $I_G$ to obtain its frequency domain representation $\text{FFT}(I_G)$ [G]. Calculate the gradient of this frequency domain representation with respect to the parameters of Gaussian $i$, denoted as $\nabla_{g_i} \text{FFT}(I_G)$ [S1, unofficial].
3.  **Normalize Scores:** Compute the normalization terms for the spatial and frequency scores by aggregating over all primitives $j$ [G]:
    *   $||\tilde{U}_s||^2 = \sum_j (\nabla_{g_j} I_G)^2$
    *   $||\tilde{U}_f||^2 = \sum_j (\nabla_{g_j} \text{FFT}(I_G))^2$
4.  **Calculate Final Score:** Compute the Spatio-spectral Pruning Score $\tilde{U}_i^*$ for each Gaussian $i$ using the formula:
    $$ \tilde{U}_i^* = \lambda_s \frac{(\nabla_{g_i} I_G)^2}{||\tilde{U}_s||^2} + \lambda_f \frac{(\nabla_{g_i} \text{FFT}(I_G))^2}{||\tilde{U}_f||^2} $$
    [S1, unofficial]
5.  **Prune:** Iteratively remove low-score points that are relatively unimportant across both spatial and spectral domains [S1, unofficial]. This is typically done when a pruning criterion is met, such as when the reconstruction loss $L_1^{(t)}$ is sufficiently lower than the previous loss $L_1^{(t-1)}$ (e.g., $L_1^{(t)} \le \beta \cdot L_1^{(t-1)}$ with $\beta=0.95$) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_gradient(rendered_tensor, target_params, retain_graph=True):
    """Compute gradients of rendered_tensor w.r.t. target_params via automatic differentiation [G]."""
    return torch.autograd.grad(rendered_tensor, target_params, grad_outputs=torch.ones_like(rendered_tensor), retain_graph=retain_graph)

def compute_sps_score(gaussians, rendered_image, lambda_s, lambda_f):
    """
    Compute the Spatio-spectral Pruning Score for each Gaussian.
    
    Args:
        gaussians: List of Gaussian primitives. Each primitive has a 'params' attribute containing trainable tensors.
        rendered_image: The current rendered image tensor (H, W, C).
        lambda_s: Weight for spatial term.
        lambda_f: Weight for frequency term.
        
    Returns:
        scores: List of Spatio-spectral Pruning Scores for each Gaussian.
    """
    n = len(gaussians)
    spatial_gradients_sq = []
    spectral_gradients_sq = []
    
    # Precompute FFT of the rendered image once
    fft_image = torch.fft.fft2(rendered_image)
    
    # Step 1 & 2: Compute gradients for each Gaussian
    for i in range(n):
        # Compute spatial gradient: gradient of rendered image w.r.t Gaussian i parameters
        grad_spatial = compute_gradient(rendered_image, gaussians[i].params)
        # Flatten and compute squared L2 norm of the gradient tensor
        spatial_gradients_sq.append(torch.sum(torch.stack([g**2 for g in grad_spatial])))
        
        # Compute spectral gradient: gradient of FFT(rendered image) w.r.t Gaussian i parameters
        grad_spectral = compute_gradient(fft_image, gaussians[i].params)
        spectral_gradients_sq.append(torch.sum(torch.stack([g**2 for g in grad_spectral])))
        
    # Step 3: Compute normalization terms (aggregate over all primitives)
    norm_spatial = sum(spatial_gradients_sq)
    norm_spectral = sum(spectral_gradients_sq)
    
    # Handle division by zero if no gradients exist
    if norm_spatial == 0:
        norm_spatial = 1e-8
    if norm_spectral == 0:
        norm_spectral = 1e-8
        
    # Step 4: Calculate final scores
    scores = []
    for i in range(n):
        score = (lambda_s * spatial_gradients_sq[i] / norm_spatial) + \
                (lambda_f * spectral_gradients_sq[i] / norm_spectral)
        scores.append(score)
        
    return scores

def prune_gaussians(gaussians, scores, threshold):
    """
    Remove Gaussians with scores below the threshold.
    
    Args:
        gaussians: List of Gaussian primitives.
        scores: List of Spatio-spectral Pruning Scores.
        threshold: Minimum score to keep a Gaussian.
        
    Returns:
        pruned_gaussians: List of Gaussians with scores >= threshold.
    """
    pruned_gaussians = []
    for i, g in enumerate(gaussians):
        if scores[i] >= threshold:
            pruned_gaussians.append(g)
    return pruned_gaussians
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If all gradients are zero (e.g., early training or static scene), normalization terms become zero. A small epsilon ($10^{-8}$) should be added to denominators [G].
*   **FFT Precision:** The FFT operation is global. For very large images, memory and computational cost may be high [G].
*   **Gradient Computation:** Computing gradients w.r.t. FFT coefficients requires differentiable FFT operations, which are supported in modern deep learning frameworks (e.g., PyTorch's `torch.fft`) [G].

## Subtopics

### Spectral Entropy Visualization
Spectral entropy maps are visualized after optimization to indicate Gaussian quality [S2]. Bluer regions indicate lower spectral entropy and more needle-like degraded Gaussians, while greener regions represent higher spectral entropy without noticeable needle-like artifacts [S2]. Methods with a 3D smoothing filter show reduced needle-like Gaussian artifacts because the 3D filter increases the spectral entropy of the Gaussians [S2]. Spectral-GS eliminates these artifacts and enhances details for more photorealistic rendering [S2].

## Operating characteristics
*   **Time Complexity:** The addition of FFT and spectral gradient computation increases the per-step computational cost compared to spatial-only pruning [S1, unofficial]. FFT is $O(N \log N)$ for an image of size $N$, and gradient computation is proportional to the number of primitives [G].
*   **Memory Complexity:** Requires storing the FFT of the rendered image and its gradients, increasing memory usage [G].
*   **Measured Performance:** The method achieves comparable or superior rendering quality with 90% fewer primitives on the Mip-NeRF 360, Tanks & Temples, and Deep Blending datasets [S1, unofficial].
*   **Strengths:** Stable pruning by considering both spatial and frequency information; prevents removal of primitives essential for sharp structures [S1, unofficial].
*   **Limitations:** Increased computational overhead due to FFT and spectral gradient calculation [S1, unofficial].
*   **When to Use:** When stable pruning across spatial and spectral domains is needed to prevent removal of sharp-structure primitives [S1, unofficial].
*   **When Not to Use:** In real-time applications with strict latency constraints where the overhead is prohibitive [G].

## Background
The Spatio-spectral Pruning Score was introduced in the paper "Prune Wisely, Reconstruct Sharply: Compact 3D Gaussian Splatting via Adaptive Pruning and Difference-of-Gaussian Primitives" [S1, unofficial]. It addresses the inefficiency and instability of existing pruning schedules, where fixed or uniform pruning may remove important primitives too early or occur too late [S1, unofficial]. The method is part of a broader effort to create compact 3D Gaussian Splatting models by adaptively pruning and introducing novel primitives like the 3D Difference-of-Gaussians (3D-DoG) [S1, unofficial].

## Sources
[S1] Prune Wisely, Reconstruct Sharply: Compact 3D Gaussian Splatting via Adaptive Pruning and Difference-of-Gaussian Primitives, https://doi.org/10.48550/arXiv.2602.24136, fetched 2026-10-29 (unofficial)
[S2] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
