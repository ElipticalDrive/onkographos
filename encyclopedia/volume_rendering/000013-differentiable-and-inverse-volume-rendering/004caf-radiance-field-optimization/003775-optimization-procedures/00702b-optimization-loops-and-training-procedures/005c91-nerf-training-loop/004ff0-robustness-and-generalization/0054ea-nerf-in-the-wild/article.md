# NeRF in the Wild

Also called: Martin-Brualla et al, NeRF-W (NeRF in the Wild), Neural Radiance Fields for Unconstrained Photo Collections

## Overview
NeRF in the Wild (NeRF-W) is an extension of Neural Radiance Fields designed to handle unconstrained, "in-the-wild" photo collections where strict consistency assumptions fail due to variable illumination, auto-exposure, and transient occluders [S1][S4, unofficial]. It disentangles the scene into a shared static geometry and image-dependent components: a learned low-dimensional appearance embedding for photometric variations and a secondary volumetric radiance field with uncertainty modeling for transient objects [S1, S2]. Unlike its siblings, NeRF-W explicitly models both appearance and transient geometry simultaneously, whereas [Aug-NeRF](10294-aug-nerf.md) focuses on robustness via perturbations, [NeRF Ensemble with Conjoint Pruning](12608-nerf-ensemble-with-conjoint-pruning.md) on compression, and [ContraNeRF](13659-contranerf.md) on cross-view consistency without per-scene optimization [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ images $\{I_i\}$ of the same scene; 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, and image index $i$ [S1].
*   **Outputs:** Rendered color $\hat{C}_i(\mathbf{r})$ for a ray $\mathbf{r}$; static density $\sigma(\mathbf{x})$, static color $\mathbf{c}_i(\mathbf{x}, \mathbf{d})$, transient density $\sigma_i^{(\tau)}(\mathbf{x})$, transient color $\mathbf{c}_i^{(\tau)}(\mathbf{x}, \mathbf{d})$, and uncertainty variance $\beta_i(\mathbf{r})^2$ [S1].

**Data Structures:**
1.  **Static MLP ($MLP_{\theta_1}$):** Takes $\mathbf{x}$ and positional encoding $\gamma(\mathbf{x})$ to output static density $\sigma(\mathbf{x})$ and a latent geometry vector $\mathbf{z}(\mathbf{x})$ [S1].
2.  **Appearance Embedding ($\mathbf{l}_i^{(a)}$):** A learnable vector of length $n^{(a)}$ optimized per image $i$ [S1].
3.  **Color MLP ($MLP_{\theta_2}$):** Takes $\mathbf{z}(\mathbf{x})$, viewing direction $\mathbf{d}$ (encoded), and $\mathbf{l}_i^{(a)}$ to output static color $\mathbf{c}_i(\mathbf{x}, \mathbf{d})$ [S1].
4.  **Transient MLP ($MLP_{\theta_3}$):** Takes $\mathbf{x}$, $\mathbf{d}$, and a transient embedding $\mathbf{l}_i^{(\tau)}$ (length $n^{(\tau)}$) to output transient density $\sigma_i^{(\tau)}(\mathbf{x})$ and transient color $\mathbf{c}_i^{(\tau)}(\mathbf{x}, \mathbf{d})$ [S1].
5.  **Uncertainty Network:** Predicts the variance $\beta_i(\mathbf{r})^2$ for each ray to model heteroscedastic observation noise [S1].

**Numbered Steps:**

1.  **Initialization:** Initialize MLPs with random weights and embeddings to small random values [G].
2.  **Sampling:** For each training image $I_i$, cast rays through the pixel grid [G]. Sample $K$ points $\{t_k\}_{k=1}^K$ along each ray using stratified or importance sampling based on a coarse model [S1].
3.  **Static Query:** For each point $t_k$, query $MLP_{\theta_1}$ to get $\sigma(t_k)$ and $\mathbf{z}(t_k)$ [S1].
4.  **Static Color Query:** Query $MLP_{\theta_2}$ with $\mathbf{z}(t_k)$, $\mathbf{d}$, and $\mathbf{l}_i^{(a)}$ to get static color $\mathbf{c}_i(t_k)$ [S1].
5.  **Transient Query:** Query $MLP_{\theta_3}$ with $t_k$, $\mathbf{d}$, and $\mathbf{l}_i^{(\tau)}$ to get transient density $\sigma_i^{(\tau)}(t_k)$ and transient color $\mathbf{c}_i^{(\tau)}(t_k)$ [S1].
6.  **Uncertainty Query:** Query the uncertainty network with $t_k$ and $\mathbf{d}$ to get per-sample variance predictions, then average them per ray to obtain $\beta_i(\mathbf{r})^2$ [G].
7.  **Rendering (Composite):** Compute the expected color $\hat{C}_i(\mathbf{r})$ by alpha-compositing both static and transient components [S1]:
    $$
    \hat{C}_i(\mathbf{r}) = \sum_{k=1}^K \alpha_k \mathbf{c}_i(t_k) + \sum_{k=1}^K \alpha_k^{(\tau)} \mathbf{c}_i^{(\tau)}(t_k)
    $$
    where the transmittance $T_i(t_k)$ accounts for both static and transient densities:
    $$
    T_i(t_k) = \exp\left( -\sum_{k'=1}^{k-1} (\sigma(t_{k'}) + \sigma_i^{(\tau)}(t_{k'})) \delta_{k'} \right)
    $$
    and the standard volume rendering weights are $\alpha_k = T_i(t_k)(1 - \exp(-\sigma(t_k)\delta_k))$ and $\alpha_k^{(\tau)} = T_i(t_k)(1 - \exp(-\sigma_i^{(\tau)}(t_k)\delta_k))$ [G].
8.  **Loss Calculation:** Compute the loss $L_i(\mathbf{r})$ for the ray [S1]:
    $$
    L_i(\mathbf{r}) = \frac{\|C_i(\mathbf{r}) - \hat{C}_i(\mathbf{r})\|^2}{2\beta_i(\mathbf{r})^2} + \frac{\log \beta_i(\mathbf{r})^2}{2} + \frac{\lambda_u}{2K} \sum_{k=1}^K \sigma_i^{(\tau)}(t_k)
    $$
    The first two terms are the negative log-likelihood of the color difference assuming Gaussian noise with variance $\beta_i(\mathbf{r})^2$ [S1]. The third term is an L1 regularization on transient density to prevent it from explaining static features [S1].
9.  **Coarse Loss:** Additionally, compute a coarse rendering $\hat{C}_c^i(\mathbf{r})$ using only the static head and appearance embeddings, and add $\frac{1}{2} \| C_i(\mathbf{r}) - \hat{C}_c^i(\mathbf{r}) \|^2$ to the loss [S1].
10. **Optimization:** Minimize the total loss over all rays and images using the Adam optimizer [S1]. Optimize MLP parameters $\theta$ and embeddings $\{\mathbf{l}_i^{(a)}\}, \{\mathbf{l}_i^{(\tau)}\}$ [S1].
11. **Test-Time Evaluation:** For a test image, optimize a single appearance embedding $\mathbf{l}^{(a)}$ using only the left half of the image to avoid leakage, then evaluate metrics on the right half [S1]. Render only static $\sigma(\mathbf{x})$ and $\mathbf{c}(\mathbf{x}, \mathbf{d})$ by omitting transient and uncertainty fields [S1].

**Parameters:**
*   $\lambda_u$: Regularization weight for transient density. Not given in the sources.
*   $\beta_{min}$: Hyperparameter $>0$ added to the softplus activation for $\beta_i(\mathbf{x})^2$ to ensure minimum importance [S1].
*   $n^{(a)}, n^{(\tau)}$: Dimensions of appearance and transient embeddings. Not given in the sources.
*   Batch size: 2048 [S1].
*   Training steps: 300,000 [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def softplus(x, beta_min):
    # Shifted softplus to ensure minimum variance [S1]
    return np.where(x > 20, x, np.log1p(np.exp(x))) + beta_min

def positional_encoding(x, num_freqs):
    scales = 2.0 ** np.arange(num_freqs)
    shaped = x.reshape(-1, 1, 3) * scales.reshape(1, -1, 1)
    shaped = shaped.reshape(-1, 3 * num_freqs)
    return np.concatenate([np.sin(shaped), np.cos(shaped)], axis=-1)

def sample_rays(image_index, num_rays, K, poses, images):
    # Standard ray generation from camera pose and image grid [G]
    # Returns x: (num_rays, K, 3), d: (num_rays, 3), C_i: (num_rays, 3)
    pass

def render_ray(x, d, l_a, l_tau, beta_min, lambda_u,
               mlp_static, mlp_color, mlp_transient, mlp_uncertainty,
               K, delta):
    # 1. Static Query
    sigma, z = mlp_static(x) # sigma: (B, K), z: (B, K, D)
    
    # 2. Static Color Query
    c_static = mlp_color(z, d, l_a) # (B, K, 3)
    
    # 3. Transient Query
    sigma_tau, c_tau = mlp_transient(x, d, l_tau) # sigma_tau: (B, K), c_tau: (B, K, 3)
    
    # 4. Uncertainty Query
    beta_sq_samples = softplus(mlp_uncertainty(x, d), beta_min) # (B, K)
    beta_ray_sq = np.mean(beta_sq_samples, axis=1) # (B,)
    
    # 5. Alpha Compositing
    sigma_total = sigma + sigma_tau
    cum_sum = np.cumsum(sigma_total * delta, axis=1)
    T = np.exp(-np.concatenate([np.zeros((x.shape[0], 1)), cum_sum[:, :-1]], axis=1))
    alpha = T * (1 - np.exp(-sigma * delta))
    alpha_tau = T * (1 - np.exp(-sigma_tau * delta))
    c_hat = np.sum(alpha[:, :, None] * c_static + alpha_tau[:, :, None] * c_tau, axis=1) # (B, 3)
    
    # 6. Loss Calculation (matches S1 Eq. 13)
    likelihood = np.sum((c_hat - c_hat)**2, axis=-1) / (2 * beta_ray_sq) + np.log(beta_ray_sq) / 2
    reg = (lambda_u / (2 * K)) * np.sum(sigma_tau, axis=1)
    return c_hat, beta_ray_sq, sigma_tau, likelihood, reg

def render_coarse(x, d, l_a, mlp_static, mlp_color, K, delta):
    # Coarse model uses only static head and appearance embeddings [S1]
    sigma, z = mlp_static(x)
    c_static = mlp_color(z, d, l_a)
    cum_sum = np.cumsum(sigma * delta, axis=1)
    T = np.exp(-np.concatenate([np.zeros((x.shape[0], 1)), cum_sum[:, :-1]], axis=1))
    alpha = T * (1 - np.exp(-sigma * delta))
    return np.sum(alpha[:, :, None] * c_static, axis=1)

def train_nerf_w(images, poses, mlp_static, mlp_color, mlp_transient, mlp_uncertainty, 
                 l_a, l_tau, beta_min, lambda_u, batch_size, num_steps, K, delta):
    N = len(images)
    for step in range(num_steps):
        batch_indices = np.random.choice(N, batch_size)
        total_loss = 0.0
        
        for i in batch_indices:
            x, d, C_i = sample_rays(i, batch_size, K, poses, images)
            emb_a = l_a[i]
            emb_tau = l_tau[i]
            
            c_hat, beta_ray_sq, sigma_tau, likelihood, reg = render_ray(
                x, d, emb_a, emb_tau, beta_min, lambda_u,
                mlp_static, mlp_color, mlp_transient, mlp_uncertainty,
                K, delta
            )
            
            # S1 Eq. 13: L_i(r) = ||C - C_hat||^2 / (2*beta^2) + log(beta^2)/2 + (lambda_u / 2K) * sum(sigma_tau)
            total_loss += np.mean(likelihood + reg)
            
            # S1 Eq. 14: Add coarse loss term: 0.5 * ||C_i - C_hat_c||^2
            c_hat_c = render_coarse(x, d, emb_a, mlp_static, mlp_color, K, delta)
            total_loss += 0.5 * np.mean(np.sum((C_i - c_hat_c)**2, axis=-1))
            
        # Standard Adam optimizer step on [mlp_static, mlp_color, mlp_transient, mlp_uncertainty, l_a, l_tau] [G]
        
    return mlp_static, mlp_color, mlp_transient, mlp_uncertainty, l_a, l_tau

def test_nerf_w(test_image, test_pose, mlp_static, mlp_color, beta_min):
    # Standard gradient descent to fit appearance embedding to test image [G]
    l_a_test = np.zeros((1, l_a.shape[1]))
    for _ in range(1000):
        x, d, C_i = sample_rays(0, 1, 1000, test_pose, test_image)
        c_hat = render_coarse(x, d, l_a_test, mlp_static, mlp_color, 1000, delta)
        grad = 0.5 * np.mean(2 * (c_hat - C_i))
        l_a_test -= 0.01 * grad
        
    x, d, _ = sample_rays(0, 1000, 1000, test_pose, test_image)
    sigma, z = mlp_static(x)
    c_static = mlp_color(z, d, l_a_test)
    
    # Render only static components (omit transient and uncertainty) [S1]
    cum_sum = np.cumsum(sigma * delta, axis=1)
    T = np.exp(-np.concatenate([np.zeros((x.shape[0], 1)), cum_sum[:, :-1]], axis=1))
    alpha = T * (1 - np.exp(-sigma * delta))
    c_hat = np.sum(alpha[:, :, None] * c_static, axis=1)
    
    return c_hat
```

## Subtopics

### Transient Filtering via Candidate Head
An architectural variant (e.g., in UP-NeRF) that uses a candidate head to predict transient properties (color, density, beta) alongside static properties, enabling robust pose optimization by filtering out transient occluders [S7, unofficial]. It predicts transient color $\mathbf{c}_i^{(\tau)}$, transient density $\sigma_i^{(\tau)}$, and variance $\beta_i$ using predicted candidate features $\mathbf{f}_i$ and candidate embeddings $\mathbf{l}_i^{(c)}$ [S7, unofficial]. Unlike NeRF-W, which does not isolate the transient network and relies on different architecture assumptions, this method isolates the transient network and uses deep features (DINO) for candidate filtering [S7, unofficial]. Merging transient and candidate heads degrades performance, causing failures in pose estimation and rendering quality [S7, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Training requires optimizing per-image embeddings ($N$ vectors) alongside MLP weights, increasing memory usage compared to standard NeRF [S1]. Training takes 300,000 steps [S1].
*   **Measured Performance:** On 6 landmark scenes from the Phototourism dataset, NeRF-W improves over the previous state-of-the-art (NRW) by an average margin of 4.4dB in PSNR and up to 40% in MS-SSIM [S1].
*   **Strengths:** Handles variable illumination, auto-exposure, and transient occluders (pedestrians) in unconstrained photo collections [S1][S4, unofficial]. Enables controllable appearance by interpolating in the latent space [S1].
*   **Limitations:** Cannot handle major appearance changes (e.g., seasonal changes) [S5]. Test-time evaluation requires optimizing an appearance embedding for each test image, which can be slow [S1].
*   **When to use:** Unconstrained internet photo collections of static landmarks with varying lighting and transient objects [S1][S4, unofficial].
*   **When not to use:** Scenes with significant structural changes over time or where camera poses are unknown/unreliable [S5].

## Background
NeRF in the Wild (NeRF-W) was introduced by Martin-Brualla et al. in 2021 [S4, unofficial]. It was developed to address the limitations of NeRF in controlled settings, specifically its inability to model real-world phenomena like variable illumination and transient occluders in unstructured image collections [S1]. It was tested on large-scale image collections of tourist landmarks such as the Brandenburg Gate and the Trevi Fountain [S4, unofficial]. A subsequent development by Sun et al. (2022) used appearance embeddings but sought output in meshes rather than radiance fields [S4, unofficial].

## Sources
[S1] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S4] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S5] NEURAL RADIANCE FIELDS (NERF): REVIEW AND POTENTIAL APPLICATIONS TO DIGITAL CULTURAL HERITAGE, https://doi.org/10.5194/isprs-archives-xlviii-m-2-2023-453-2023, fetched 2026-10-29
[S6] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S7] UP-NeRF: Unconstrained Pose-Prior-Free Neural Radiance Fields, https://arxiv.org/abs/2311.03784v2, fetched 2026-10-26 (unofficial)
