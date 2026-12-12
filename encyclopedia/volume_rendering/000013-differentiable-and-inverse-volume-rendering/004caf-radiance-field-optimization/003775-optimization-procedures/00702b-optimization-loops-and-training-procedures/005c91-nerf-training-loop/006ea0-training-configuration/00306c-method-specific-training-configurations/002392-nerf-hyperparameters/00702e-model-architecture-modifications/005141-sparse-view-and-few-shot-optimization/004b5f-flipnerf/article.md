# FlipNeRF

Also called: Flipped Reflection Rays for Few-shot Novel View Synthesis

## Overview
FlipNeRF is a regularization method for few-shot novel view synthesis that generates auxiliary 'flipped reflection rays' from original input rays and estimated surface normals to improve rendering quality and surface normal accuracy with sparse inputs [S1]. Unlike existing regularization methods that focus on accurate depth estimation or pre-training methods requiring large-scale datasets, FlipNeRF is trained per scene without pre-training by leveraging these derived rays as additional training resources [S1]. It sets itself apart from Ref-NeRF by generating additional training rays without modifying the original radiance field representations, and from unseen viewpoint sampling strategies by deriving rays from estimated normals without heuristic factors [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Original input rays $\mathbf{r}$ (origin $\mathbf{o}$, direction $\mathbf{d}$), ground truth colors $\mathbf{c}^{\text{GT}}$, and a NeRF model (built upon MixNeRF) that outputs mixture density parameters for each sample along a ray [S1].
*   **Outputs:** Rendered colors $\hat{\mathbf{c}}(\mathbf{r})$ for original rays, rendered colors $\hat{\mathbf{c}}(\mathbf{r}')$ for flipped rays, and updated model parameters minimizing the total loss [S1].

**Data Structures:**
The method relies on the mixture density model framework of MixNeRF [S1]. For each sample $i$ along a ray, the model outputs:
*   Blending weights $\pi_i$ (or $w_i$ in the context of normal blending) [S1].
*   Mean color $\mu_i^{\mathbf{c}}$ [S1].
*   Scale parameters $\beta_i^c$ for each color channel $c \in \{r, g, b\}$ [S1].
*   Bottleneck features $\mathbf{b}$ (outputs of the spatial MLP) [S1].

**Numbered Steps:**

1.  **Estimate Surface Normals:**
    Calculate the estimated surface normal $\hat{\mathbf{n}}$ for a ray as the weighted sum of blending weights and estimated normal vectors $\mathbf{n}_i$ along the ray [S1]:
    $$ \hat{\mathbf{n}} = \sum_{i=1}^{M} w_i \mathbf{n}_i $$
    The underlying normal vectors $\mathbf{n}_i$ are derived from the gradient of volume density [S1]. Note that $\hat{\mathbf{n}}$ is not explicitly normalized during training; it is trained to approximate a unit vector naturally [S1].

2.  **Derive Flipped Reflection Rays:**
    For each original input ray, calculate the flipped reflection direction $\mathbf{d}'$ using the original direction $\mathbf{d}$ and the estimated normal $\hat{\mathbf{n}}$ [S1]:
    $$ \mathbf{d}' = 2(\mathbf{d} \cdot \hat{\mathbf{n}})\hat{\mathbf{n}} - \mathbf{d} $$
    Identify the position of the peak blending weight sample $p_s$ along the original ray, where the $s$-th sample has the highest blending weight [S1]:
    $$ p_s = \mathbf{o} + t_s \mathbf{d} $$
    Calculate the new origin $\mathbf{o}'$ for the flipped ray such that the $s$-th sample of the flipped ray lies at $p_s$ [S1]:
    $$ \mathbf{o}' = p_s - t_s \mathbf{d}' $$
    Define the flipped reflection ray $\mathbf{r}'(t) = \mathbf{o}' + t \mathbf{d}'$ [S1].

3.  **Apply Masking Strategy:**
    Filter out ineffective flipped rays using a masking function $M(\mathbf{r}')$ based on the angle between the estimated normal and the negative original direction [S1]:
    $$ M(\mathbf{r}') = \begin{cases} 1 & \text{if } \arccos(-(\hat{\mathbf{d}} \cdot \hat{\mathbf{n}})) < \tau \\ 0 & \text{otherwise} \end{cases} $$
    where $\hat{\mathbf{d}}$ is the normalized original direction and $\tau$ is the threshold [S1]. Only rays with $M(\mathbf{r}') = 1$ are used for training [S1].

4.  **Compute Losses:**
    *   **MSE Loss:** Standard pixel-wise mean squared error between rendered and ground truth colors for original rays [S1]:
        $$ \mathcal{L}_{\text{MSE}} = \sum_{\mathbf{r} \in \mathcal{R}} || \hat{\mathbf{c}}(\mathbf{r}) - \mathbf{c}^{\text{GT}}(\mathbf{r}) ||_2^2 $$
    *   **NLL Loss:** Negative log-likelihood loss for original rays (from MixNeRF) [S1].
    *   **NLL' Loss:** Negative log-likelihood loss for flipped rays $\mathbf{r}'$ [S1].
    *   **Uncertainty-aware Emptiness Loss (UE Loss):** Regularizes blending weights adaptively based on ray uncertainty $\rho$ to reduce floating artifacts [S1]:
        $$ l_{\text{UE}}(\mathbf{r}) = \frac{1}{M} \sum_{i=1}^{M} \log(1 + \rho \cdot \eta \cdot w_i) $$
        where $\rho = \frac{1}{3} \sum_{c}^{\{r,g,b\}} \sum_{i=1}^{M} \beta_i^c$ is the uncertainty, and $\eta$ is a scaling factor [S1]. This loss is applied to both original rays $\mathbf{r}$ and flipped rays $\mathbf{r}'$ [S1].
    *   **Bottleneck Feature Consistency Loss (BFC Loss):** Encourages consistency between bottleneck features of original rays $\mathbf{r}$ and flipped rays $\mathbf{r}'$ using Jensen-Shannon Divergence (JSD) [S1]:
        $$ l_{\text{BFC}}(\mathbf{r}, \mathbf{r}') = JSD(\psi(\mathbf{b}), \psi(\mathbf{b}')) $$
        where $\psi$ is the softmax function and $\mathbf{b}, \mathbf{b}'$ are the bottleneck features [S1].
    *   **Orientation Loss:** Penalizes backward-facing normal vectors using the underlying density gradient normal $\mathbf{n}_i$ instead of predicted normals [S1]:
        $$ l_{\text{Ori.}}(\mathbf{r}) = \sum_{i=1}^{M} w_i \max(0, \mathbf{n}_i \cdot \hat{\mathbf{d}})^2 $$

5.  **Minimize Total Loss:**
    Train the model to minimize the weighted sum of all losses [S1]:
    $$ \mathcal{L}_{\text{Total}} = \mathcal{L}_{\text{MSE}} + \lambda_1 \mathcal{L}_{\text{NLL}} + \lambda_2 \mathcal{L}_{\text{NLL}}' + \lambda_3 \mathcal{L}_{\text{UE}} + \lambda_4 \mathcal{L}_{\text{UE}}' + \lambda_5 \mathcal{L}_{\text{BFC}} + \lambda_6 \mathcal{L}_{\text{Ori.}} $$

**Parameters:**
*   **Masking Threshold $\tau$:** $90^\circ$ for Realistic Synthetic 360° and DTU datasets; $30^\circ$ for LLFF dataset [S1].
*   **Optimizer:** Adam with gradient clipping by value at 0.1 and norm at 0.1 [S1].
*   **Training Duration:** 500 pixel epochs with a batch size of 4,096 on 4 NVIDIA RTX 3090 GPUs [S1].
*   **Learning Rate Annealing:**
    *   Realistic Synthetic 360°: $[10^{-3}, 10^{-5}]$ [S1].
    *   DTU: $[2 \times 10^{-3}, 2 \times 10^{-5}]$ [S1].
    *   LLFF: $[2 \times 10^{-3}, 2 \times 10^{-5}]$ [S1].
*   **Warm-up Step:** 512 (Realistic Synthetic 360°, LLFF); 1024 (DTU) [S1].
*   **Delay Multiplier:** $10^{-2}$ (Realistic Synthetic 360°); $10^{-3}$ (DTU, LLFF) [S1].
*   **Loss Balancing Weights ($\lambda$):**
    *   $\lambda_1$ (for $\mathcal{L}_{\text{NLL}}$): Annealed from $[4.0, 10^{-3}]$ (Realistic Synthetic 360°), $[4 \times 10^{-1}, 10^{-4}]$ (DTU), $[4 \times 10^{-2}, 10^{-5}]$ (LLFF) [S1].
    *   $\lambda_2$ (for $\mathcal{L}_{\text{NLL}}'$): Annealed from $[4 \times 10^{-1}, 10^{-4}]$ (Realistic Synthetic 360°), $[4 \times 10^{-2}, 10^{-5}]$ (DTU), $[4 \times 10^{-3}, 10^{-6}]$ (LLFF) [S1].
    *   $\lambda_3$ (for $\mathcal{L}_{\text{UE}}$): Annealed from $[10^{-4}, 10^{-1}]$ (Realistic Synthetic 360°), $[10^{-5}, 10^{-2}]$ (DTU), $[10^{-4}, 10^{-1}]$ (LLFF) [S1].
    *   $\lambda_4$ (for $\mathcal{L}_{\text{UE}}'$): Annealed from $[10^{-5}, 10^{-2}]$ (Realistic Synthetic 360°), $[10^{-6}, 10^{-3}]$ (DTU), $[10^{-6}, 10^{-3}]$ (LLFF) [S1].
    *   $\lambda_5$ (for $\mathcal{L}_{\text{BFC}}$): $10^{-2}$ (Realistic Synthetic 360°), $10^{-3}$ (DTU), $10^{-5}$ (LLFF) [S1].
    *   $\lambda_6$ (for $\mathcal{L}_{\text{Ori.}}$): $10^{-1}$ (Realistic Synthetic 360°), $10^{-2}$ (DTU), $10^{-3}$ (LLFF) [S1].
    *   For each dataset, $\lambda$ values are smaller when more training views are provided to prevent over-regularization, except $\lambda_1$ [S1].

**Edge Cases and Pitfalls:**
*   **Explicit Normalization:** Using explicitly normalized surface normals ($\hat{\mathbf{n}}$) causes training instability and degenerate results (PSNR 16.72) compared to not using explicit normalization (PSNR 22.24) [S1]. In the initial training stage without explicit normalization, estimated surface normals are not unit vectors, with most $\|\hat{\mathbf{n}}\|^2$ far from 1 [S1]. During training without explicit normalization, $\hat{\mathbf{n}}$ naturally approximates a unit vector, with $\|\hat{\mathbf{n}}\|^2$ concentrated close to 1 after training [S1].
*   **Ineffective Rays:** Without the masking strategy, generated flipped rays may provide misleading training cues, leading to performance degradation [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Achieves SOTA performance on multiple benchmarks, outperforming baselines by a large margin in 3/4-view settings [S1]. On the evaluation dataset, the masking strategy with $\tau=90^\circ$ achieved PSNR 19.55, SSIM 0.767, LPIPS 0.180, and Average Error 0.101, outperforming no masking ($\tau=180^\circ$) which had PSNR 18.76 [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths and Limitations:**
    *   **Strengths:** Does not require pre-training on large datasets [S1]. Does not rely on heuristic factors for unseen view generation [S1]. Reduces floating artifacts consistently across different scene structures by considering output uncertainty [S1]. Improves surface normal accuracy, which aids depth estimation [S1].
    *   **Limitations:** Performance may degrade if ineffective rays are not masked [S1]. Requires careful tuning of loss balancing weights and masking thresholds per dataset [S1].
*   **When to use it:** Few-shot novel view synthesis with sparse input views (e.g., 3/4-view settings) [S1].
*   **When not:** When dense input views are available and pre-training is feasible [S1].

## Background
The method was introduced in [S1]. It is built upon MixNeRF, which leverages a mixture model framework [S1]. The method was evaluated on Realistic Synthetic 360°, DTU, and LLFF benchmarks [S1]. It addresses the limitation of existing regularization methods that focus on depth estimation and pre-training methods that require large datasets [S1]. It differs from Ref-NeRF by not reparameterizing outgoing radiance [S1].

## Sources
[S1] FlipNeRF: Flipped Reflection Rays for Few-shot Novel View Synthesis, https://doi.org/10.1109/iccv51070.2023.02092, fetched 2026-10-29
