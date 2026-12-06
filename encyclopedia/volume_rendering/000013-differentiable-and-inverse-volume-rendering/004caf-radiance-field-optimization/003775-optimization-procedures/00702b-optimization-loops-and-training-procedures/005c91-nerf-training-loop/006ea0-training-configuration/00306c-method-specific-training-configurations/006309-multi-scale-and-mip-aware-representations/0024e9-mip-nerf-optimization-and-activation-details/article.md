# Mip-NeRF Optimization and Activation Details

Also called: JaxNeRF Training Procedure, Mip-NeRF Misc. Changes

## Overview
This article details the specific implementation choices for training Mip-NeRF and JaxNeRF that improve optimization stability and robustness without significantly altering accuracy or speed [S1]. It addresses the "miscellaneous" changes required to make the Integrated Positional Encoding (IPE) features work effectively, including activation function selection, identity encoding removal, and a specific learning rate schedule [S1].

## How it works
### Inputs and Outputs
*   **Inputs:** Ray parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), integrated positional encoding features derived from the conical frustum geometry, and hyperparameters for the optimizer and network architecture [S1].
*   **Outputs:** Predicted density $\tau$ and color $c$ for each sample point along the ray [S1].

### Data Structures
The MLP input is a vector containing only the Integrated Positional Encoding (IPE) features [S1]. The original NeRF identity concatenation (concatenating raw position and view direction with their encodings) is removed [S1].

### Numbered Steps
1.  **Input Preparation:** Compute the IPE features for the ray interval. Do not concatenate the raw position $\mathbf{x}$ or view direction $\mathbf{d}$ to the input vector [S1].
2.  **Density Prediction:** Pass the IPE features through the MLP to predict the density $\tau$ [S1]. Apply the shifted softplus activation function to $\tau$ [S1].
3.  **View Direction Injection:** Normalize the ray direction $\mathbf{d}$ [S1]. Apply positional encoding with $L=4$ levels to $\mathbf{d}$ [S1]. Inject these encoded view directions into the last layer of the MLP [S1].
4.  **Color Prediction:** After the view direction injection, predict the color $c$ [S1]. Apply the widened sigmoid activation function to $c$ [S1].

### Formulas
**Density Activation (Shifted Softplus):**
$$ \tau = \log(1 + \exp(x - 1)) $$
where $x$ is the raw MLP output for density [S1]. The shift by $-1$ is equivalent to initializing the bias to $-1$, resulting in small initial $\tau$ values [S1].

**Color Activation (Widened Sigmoid):**
$$ c = \frac{1 + 2\epsilon}{1 + \exp(-x)} - \epsilon $$
where $x$ is the raw MLP output for color and $\epsilon = 0.001$ [S1]. This saturation outside $[0, 1]$ prevents optimization failure when explaining black or white pixels [S1].

**Learning Rate Schedule:**
$$ \eta_i = \left(\lambda_w + (1 - \lambda_w) \sin\left(\frac{\pi}{2} \operatorname{clip}\left(\frac{i}{n_w}, 0, 1\right)\right)\right) \times \left(\exp\left((1 - \frac{i}{n}) \log(\eta_0) + \frac{i}{n} \log(\eta_n)\right)\right) $$
where:
*   $i$ is the current iteration [S1].
*   $n$ is the total number of iterations [S1].
*   $n_w$ is the number of warmup iterations [S1].
*   $\eta_0$ is the initial learning rate [S1].
*   $\eta_n$ is the final learning rate [S1].
*   $\lambda_w$ is a warmup scale factor annealed from $0.01$ to $1$ during the warmup period [S1].

### Parameters
*   **Optimizer:** Adam [S1].
*   **Total Iterations ($n$):** 1,000,000 [S1].
*   **Batch Size:** 4,096 [S1].
*   **Initial Learning Rate ($\eta_0$):** $5 \times 10^{-4}$ [S1].
*   **Final Learning Rate ($\eta_n$):** $5 \times 10^{-6}$ [S1].
*   **Warmup Iterations ($n_w$):** 2,500 [S1].
*   **Warmup Scale Factor ($\lambda_w$):** Annealed from $0.01$ to $1$ during the first $n_w$ iterations [S1].
*   **View Direction PE Levels ($L$):** 4 [S1].

### Edge Cases and Pitfalls
*   **Catastrophic Failure:** Using standard ReLU for density can cause the MLP to emit negative values everywhere, resulting in zero gradients and optimization failure. The shifted softplus prevents this [S1].
*   **Black/White Pixel Saturation:** Standard sigmoid saturation can cause training to fail when trying to explain extreme pixel values. The widened sigmoid avoids this [S1].
*   **Identity Concatenation:** Keeping the identity encoding makes the formalization of IPE features challenging and does not meaningfully improve performance [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(v, levels):
    """Computes sinusoidal positional encoding for vector v with given levels [G]."""
    pe = []
    for coord in v:
        for l in range(levels):
            freq = 2.0 ** l
            pe.append(math.sin(freq * coord))
            pe.append(math.cos(freq * coord))
    return pe

def predict_mipnerf(ipe_features, ray_direction, i, n, n_w, eta_0, eta_n):
    # Step 1: Density Prediction with Shifted Softplus
    # MLP forward pass on IPE features (exact layer dimensions and weights not provided in sources [G])
    raw_density = 0.0  # Actual MLP output
    density = math.log(1 + math.exp(raw_density - 1))

    # Step 2: View Direction Injection
    d_normalized = ray_direction / math.sqrt(sum(d**2 for d in ray_direction))
    view_pe = positional_encoding(d_normalized, levels=4)
    # Inject view_pe into the last layer of the MLP after density prediction but before color prediction [S1]

    # Step 3: Color Prediction with Widened Sigmoid
    # MLP forward pass with injected view direction (exact layer dimensions and weights not provided in sources [G])
    raw_color = 0.0  # Actual MLP output
    epsilon = 0.001
    color = (1 + 2 * epsilon) / (1 + math.exp(-raw_color)) - epsilon

    # Step 4: Learning Rate Calculation
    clip_val = min(max(i / n_w, 0), 1)
    warmup_factor = 0.01 + 0.99 * math.sin((math.pi / 2) * clip_val)
    log_annealing = math.exp((1 - i / n) * math.log(eta_0) + (i / n) * math.log(eta_n))
    lr = warmup_factor * log_annealing

    return density, color, lr
```

## Subtopics

### Alternative Gaussian Positional Encoding
An alternative to IPE involves concatenating the positional encoding of the mean $\mu$ ($L=12$) with the positional encoding of the vectorized upper triangular part of the signed covariance matrix $\Sigma$ ($L=2$) [S1]. This approach performs comparably to IPE but is sensitive to hyperparameters $L$ and covariance parameterization, whereas IPE is hyperparameter-free and compact [S1]. IPE is insensitive to off-diagonal elements of $\Sigma$, but experiments show that modeling this correlation does not improve accuracy [S1].

### Reflected Cone Derivation
A geometric derivation to shift the origin of a reflected ray so that its cone radius matches the incident ray's cone radius at the intersection point, ensuring consistent view-dependent appearance for reflections [S2]. The condition for equating radii is $\dot{r}\|\bar{\mathbf{x}} - \mathbf{o}\| = \dot{r}'\|\bar{\mathbf{x}} - \mathbf{o}'\|$, where $\dot{r}$ is the incident ray radius parameter, $\bar{\mathbf{x}}$ is the intersection point, $\mathbf{o}$ is the incident ray origin, $\dot{r}'$ is the reflected ray radius parameter, and $\mathbf{o}'$ is the reflected ray origin [S2].

### Mip-NeRF Covariance Annealing
A technique to define the covariance matrix $\Sigma$ of the ray interval Gaussian distribution using a linearly annealed scale parameter $\lambda_\Sigma$, rather than deriving it from camera geometry [S3, unofficial]. $\Sigma = \lambda_\Sigma^2 I_3$. $\lambda_\Sigma$ is linearly annealed from $5 \times 10^{-2}$ to $2 \times 10^{-3}$ over the first 5,000 steps of optimization (out of 15,000 total) [S3, unofficial].

### PL-MipNeRF
A variant of Mip-NeRF that integrates the piecewise linear opacity formulation into the volume rendering integral as a drop-in replacement [S4]. It shows significant improvement over baseline Mip-NeRF in difficult scenarios such as fine texture details (Chair) and grazing angle views (Mic) [S4].

## Operating characteristics
*   **Training Time:** Mip-NeRF is 13x faster to train than a brute-force supersampling baseline (16 rays/pixel) [S1].
*   **Evaluation Speed:** Mip-NeRF is 16x faster to evaluate than the supersampling baseline [S1].
*   **Quality:** Mip-NeRF outperforms brute-force supersampling in quality metrics (PSNR, SSIM, LPIPS) [S1].
*   **Stability:** The specific activation functions and learning rate schedule improve training stability, particularly with large learning rates, though they do not significantly change accuracy or speed [S1].
*   **Memory:** The removal of identity concatenation reduces input dimensionality slightly, but the primary memory benefit comes from the efficient IPE representation compared to storing multiple scale-specific models [S1].

## Background
The optimization details originate from the "Miscellaneous Changes" section of the Mip-NeRF paper, intended to improve reproducibility and robustness [S1]. The JaxNeRF codebase implements the learning rate schedule and training loop [S1]. The reflected cone derivation is detailed in NeRF-Casting [S2]. Mip-NeRF covariance annealing is used in DreamFusion [S3, unofficial]. PL-MipNeRF is described in "NeRF Revisited" [S4].

## Sources
[S1] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S2] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
[S3] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S4] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26
