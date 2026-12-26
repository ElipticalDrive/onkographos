# NGP-ERGAS

Also called: Instant Neural Graphics Primitives with ERGAS

## Overview
NGP-ERGAS is a regularization and loss function strategy for Instant Neural Graphics Primitives (Instant-NGP) that improves fine detail reconstruction in novel view synthesis by incorporating nonlocal structural information [S1]. Unlike standard Instant-NGP, which computes loss per-pixel independently, NGP-ERGAS groups GPU threads into custom blocks to compute the Relative Dimensionless Global Error (ERGAS) loss, addressing the inability of previous nonlocal methods like S3IM to run on Instant-NGP's tile-independent parallel architecture [S1]. It sets itself apart by using a thread-based strategy with ERGAS loss to incorporate nonlocal structural information, avoiding the heavy computational cost of patch-based SSIM methods like S3IM [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Initial NeRF network parameters $\Theta$, a batch of rays (pixels), ground truth image colors $C$, and hyperparameters $M_1$ (thread block size), $\lambda_1$ (ERGAS weight), $\lambda_2$ (SSIM weight) [S1].
*   **Outputs:** Updated network parameters $\Theta$ [S1].

**Data Structures**
*   **Custom Thread Block:** A set of $M_1$ threads [S1].
*   Defined by an index range $[m_{min}, m_{max}]$ centered on a dominant thread index $\hat{m}$ [S1].
    *   $m_{min} = \lceil \hat{m} - M_1/2 \rceil$ [S1].
    *   $m_{max} = \lfloor \hat{m} + M_1/2 \rfloor$ [S1].
*   The thread with index $\hat{m}$ is the **dominant thread** [S1].
*   Other threads in the block are **auxiliary threads** [S1].
*   If an auxiliary thread index is 0 or out of the valid image range, it is skipped [S1].
*   **Color Vectors:** For each thread $m$, $C(m)$ is the ground truth RGB color vector, and $\hat{C}(m)$ is the rendered RGB color vector [S1].

**Parameters**
*   $M_1$: Number of threads in a custom thread block. Adjustable. Typical values are not explicitly stated, but it defines the minibatch size for the ERGAS calculation [S1].
*   $\lambda_1$: Weight parameter for the ERGAS term. Determined experimentally [S1].
*   $\lambda_2$: Weight coefficient for the SSIM loss term. Determined experimentally after fixing $\lambda_1$ [S1].
*   Training steps: 4000 steps (as used in reported experiments) [S1].

**Formulas**
1.  **ERGAS for a Thread Block:**
    For RGB images, the number of bands $K=3$. The spatial resolution ratio $h/l=1$. The ERGAS for a specific thread block is computed as [S1]:
    $$
    \text{ERGAS} = 100 \sqrt{\frac{1}{3} \sum_{k=1}^{3} \left( \frac{\frac{1}{M_1} \sum_{m=1}^{M_1} (C_k^m - \hat{C}_k^m)^2}{\left(\frac{1}{M_1} \sum_{m=1}^{M_1} C_k^m\right)^2} \right)}
    $$
    Where $C_k^m$ is the ground truth color value of the $k$-th band (channel) for the pixel corresponding to the $m$-th thread, and $\hat{C}_k^m$ is the rendered color value [S1].

2.  **Average ERGAS Error ($E$):**
    The average ERGAS value over all threads $\hat{m}$ in the block is [S1]:
    $$
    E(\hat{m}, M_1) = \frac{1}{M_1} \sum_{\hat{m}=1}^{M_1} \text{ERGAS}(\hat{C}(\hat{m}) - C(\hat{m}))
    $$
    Where $\hat{C}(\hat{m})$ and $C(\hat{m})$ denote the sets of rendered and ground truth colors for the threads in the block [S1]. Since ERGAS is computed globally over the block, averaging it over the $M_1$ threads yields the same ERGAS value [S1].

3.  **ERGAS Loss Term ($L_{ERGAS}$):**
    Since ERGAS itself does not directly yield a differentiable gradient suitable for standard backpropagation in this context, it is merged with the original color loss (MSE) of the dominant thread [S1]:
    $$
    L_{ERGAS}(\Theta) = \frac{1}{|\Omega|} \sum_{\hat{m} \in \Omega} \| C(\hat{m}) - \hat{C}(\hat{m}) + \lambda_1 E(\hat{m}, M_1) \|^2
    $$
    Where $\Omega$ is the set of pixels in the batch and $|\Omega|$ is the number of pixels [S1].

4.  **SSIM Loss ($L_{SSIM}$):**
    $$
    L_{SSIM} = 1 - \text{SSIM}
    $$
    Where SSIM is the Structural Similarity Index [S1].

5.  **Total Loss ($L_{all}$):**
    $$
    L_{all} = L_{ERGAS} + \lambda_2 L_{SSIM}
    $$
    [S1]

**Algorithm Steps**
1.  Initialize NeRF network parameters $\Theta$ [S1].
2.  While stopping criterion is not met:
3.  Select a current pixel as the dominant thread $\hat{m}$ [S1].
4.  Randomly select $M_1 - 1$ other pixels to form a data minibatch of rays. The threads corresponding to these $M_1$ pixels form a custom thread block [S1].
5.  Retrieve the ground truth color $C(\hat{m})$ for the dominant thread [S1].
6.  Compute the rendered colors $\hat{C}(m)$ for all threads $m$ in the custom thread block using the current network parameters $\Theta$ [S1].
7.  Calculate the ERGAS value for the thread block using the formula above [S1].
8.  Compute the average error $E(\hat{m}, M_1)$ for the block [S1].
9.  Calculate $L_{ERGAS}(\Theta)$ by adding $\lambda_1 E(\hat{m}, M_1)$ to the color difference term for the dominant thread and averaging over the batch [S1].
10. Calculate $L_{SSIM}$ for the batch [S1].
11. Compute the total loss $L_{all} = L_{ERGAS} + \lambda_2 L_{SSIM}$ [S1].
12. Compute the gradient $\nabla L_{all}(\Theta)$ [S1].
13. Update $\Theta$ using a gradient descent optimizer [S1].
14. End While.
15. Return updated $\Theta$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_ngp_ergas(network, ground_truth, rays, M1, lambda1, lambda2, optimizer, max_steps):
    """
    Trains an Instant-NGP style network using the NGP-ERGAS loss function.
    """
    theta = network.get_parameters()
    
    for step in range(max_steps):
        # 1. Form custom thread block: 1 dominant + M1-1 auxiliary
        dominant_idx = rays[0]
        auxiliary_indices = rays[1:M1]
        block_indices = [dominant_idx] + auxiliary_indices
        
        # 2. Render colors for the block
        rendered = [network(r, theta) for r in block_indices]
        gt = [ground_truth[r] for r in block_indices]
        
        # 3. Compute ERGAS for the block (Eq. 7)
        ergas_sum = 0.0
        for k in range(3):  # RGB channels
            gt_vals = [c[k] for c in gt]
            pred_vals = [c[k] for c in rendered]
            mean_gt = sum(gt_vals) / len(gt_vals)
            rmse_sq = sum((g - p)**2 for g, p in zip(gt_vals, pred_vals)) / len(gt_vals)
            if mean_gt > 1e-6:
                ergas_sum += rmse_sq / (mean_gt ** 2)
            else:
                ergas_sum += 0.0  # Fallback for zero mean
        ergas_val = 100.0 * (ergas_sum / 3.0) ** 0.5
        
        # 4. Compute average error E(m_hat, M1) (Eq. 8)
        # ERGAS is computed globally over the block; averaging over threads yields the same value [S1]
        E_val = ergas_val 
        
        # 5. Compute L_ERGAS (Eq. 9)
        # || C - Ĉ + λ1 * E ||^2 summed over block, divided by M1
        l_ergas = 0.0
        for i in range(M1):
            diff_sq = sum((gt[i][k] - rendered[i][k] + lambda1 * E_val)**2 for k in range(3))
            l_ergas += diff_sq
        l_ergas /= M1
        
        # 6. Compute L_SSIM (Eq. 10)
        # SSIM computation not detailed in sources; standard implementation assumed [G].
        l_ssim = 0.0  # Placeholder value for demonstration
        
        # 7. Total loss (Eq. 11)
        l_all = l_ergas + lambda2 * l_ssim
        
        # 8. Backpropagation
        optimizer.zero_grad()
        l_all.backward()
        optimizer.step()
        
    return network
```

**Edge Cases and Pitfalls**
*   **Boundary Conditions:** If an auxiliary thread index in the custom thread block is 0 or out of the valid image range, it must be skipped during ERGAS calculation [S1].
*   **Gradient Computation:** ERGAS itself does not directly calculate gradients in the standard sense used by the loss function formulation; it is averaged and merged with the original color loss to enable backpropagation [S1].
*   **Computational Cost:** Unlike S3IM, which requires $M$ times random patch forming and SSIM computing per pixel (heavy cost), NGP-ERGAS uses a thread-based strategy to reduce cost [S1]. However, the mutual influence between pixels in the thread block introduces a slight decrease in rendering and reconstruction efficiency compared to standard Instant-NGP [S1].
*   **Hardware Constraints:** DVGO-S3IM requires an L40 GPU with 48 GB memory, whereas NGP-ERGAS runs on an RTX 4060, making direct time comparisons with DVGO-S3IM potentially misleading due to hardware differences [S1].

## Operating characteristics
*   **Time Complexity:** Slightly higher than standard Instant-NGP due to the centralized consideration of the custom thread block and the mutual influence between pixels [S1].
*   **Memory Complexity:** Approximately 10K network parameters, similar to Instant-NGP, and significantly lower than DVGO-S3IM (~22K parameters) [S1].
*   **Measured Performance:**
    *   **NeRF_synthetic Lego:** PSNR 34.093 (vs 34.203 Standard), SSIM 0.99910 (vs 0.99907 Standard), Time 51s (vs 51s Standard) [S1].
    *   **NeRF_synthetic Drums:** PSNR 25.515 (vs 25.507 Standard), SSIM 0.99240 (vs 0.99211 Standard), Time 51s (vs 49s Standard) [S1].
    *   **NeRF_synthetic Ship:** PSNR 29.175 (vs 28.901 Standard), SSIM 0.99854 (vs 0.99843 Standard), Time 50s (vs 48s Standard) [S1].
    *   **Tanks & Temple Family:** PSNR 29.639 (vs 26.902 Instant-NGP), SSIM 0.91487 (vs 0.91068 Instant-NGP), Time 62s (vs 76s Instant-NGP) [S1].
    *   **Ship with Gaussian Noise:** PSNR 19.545 (vs 19.384 Standard), SSIM 0.98992 (vs 0.98899 Standard), Time 44s (vs 40s Standard) [S1].
*   **Scaling:** Improves PSNR, SSIM, LPIPS, and UQI compared to standard Instant-NGP [S1].
*   **Strengths:** Improves PSNR, SSIM, LPIPS, and UQI metrics; performs well on scenes with added Gaussian noise, surpassing Instant-NGP on evaluation indices; lower parameter count (~10K) than DVGO-S3IM (~22K); runs on consumer hardware (RTX 4060) [S1].
*   **Limitations:** Slightly inferior running times compared to standard Instant-NGP due to pixel mutual influence [S1].
*   **When to Use:** When fine detail reconstruction and structural integrity are prioritized over raw training speed, and when running on hardware with limited memory (e.g., RTX 4060 vs L40) [S1].

## Background
*   **Origin:** Introduced in the paper "NGP-ERGAS: Revisit Instant Neural Graphics Primitives with the Relative Dimensionless Global Error in Synthesis" published in *Comput Mater Contin* in 2025 [S1].
*   **History:** Developed to address the limitation that S3IM (which uses random patch forming and SSIM) could not be applied to Instant-NGP due to its parallel programming technique (one thread per pixel) and inapplicability of tiles-based rendering [S1]. NGP-ERGAS transforms the pixel-based strategy into a thread-based strategy using custom thread blocks and ERGAS loss to incorporate nonlocal structural information efficiently [S1].
*   **Usage:** Evaluated on NeRF_synthetic, Tanks & Temple, and DL3DV datasets [S1].

## Sources
[S1] NGP-ERGAS: Revisit Instant Neural Graphics Primitives with the Relative Dimensionless Global Error in Synthesis, https://doi.org/10.32604/cmc.2025.063693, fetched 2026-10-26
