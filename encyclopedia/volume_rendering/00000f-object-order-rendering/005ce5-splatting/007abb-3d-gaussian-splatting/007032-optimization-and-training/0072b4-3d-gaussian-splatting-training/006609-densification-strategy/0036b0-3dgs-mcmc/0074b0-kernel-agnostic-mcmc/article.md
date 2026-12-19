# Kernel-Agnostic MCMC

Also called: Kernel-Agnostic Markov Chain Monte Carlo

## Overview
Kernel-Agnostic MCMC is an optimization strategy for 3D Gaussian Splatting that replaces heuristic densification rules with a probabilistic Markov Chain Monte Carlo (MCMC) framework [S1]. It treats primitive opacity as a probability to identify "dead" primitives and respawn them, ensuring densification preserves the underlying scene representation regardless of the specific splatting kernel used [S1]. Unlike its sibling [3DGS-MCMC](7852-3dgs-mcmc.md), which relies on Gaussian-specific scale adjustments and logit-based noise, this method uses opacity regularization and a Beta Kernel noise function to achieve kernel-agnostic stability and exploration [S1].

## How it works
The method reinterprets the Gaussian cloud as samples from an underlying probability distribution [S1]. It guides the life cycle of primitives (spawn/prune) by adjusting opacity and position, using noise to encourage exploration and prevent overfitting [S1].

### Inputs and Outputs
*   **Inputs:** Current primitive parameters (position $\mu$, covariance $\Sigma$, opacity $o$), learning rate $\lambda_{\text{Ir}}$, hyperparameters $\lambda_{\text{SSIM}}$, $\lambda_o$, $\lambda_{\Sigma}$, $\lambda_{\epsilon}$, and noise scale parameter $b'$ [S1].
*   **Outputs:** Updated primitive parameters for the next optimization step [S1].

### Data Structures
Primitives are defined by:
*   $\mu$: Position vector [S1].
*   $\Sigma$: Covariance matrix [S1].
*   $o$: Opacity scalar [S1].
*   $f(x)$: The splatting kernel function (e.g., Gaussian, Beta) [S1].

### Formulas and Parameters

**1. Composite Loss Function**
The total loss $\mathcal{L}$ combines rendering accuracy with regularization terms to encourage densification and exploration [S1]:

$$
\mathcal{L} = (1 - \lambda_{\text{SSIM}}) \mathcal{L}_1 + \lambda_{\text{SSIM}} \mathcal{L}_{\text{SSIM}} + \lambda_o \sum_i |o_i| + \lambda_{\Sigma} \sum_i \sum_j |\sqrt{\text{eig}_j(\Sigma_i)}|
$$

Where:
*   $\mathcal{L}_1$: Pixel-wise L1 loss [S1].
*   $\mathcal{L}_{\text{SSIM}}$: Structural Similarity Index Measure loss [S1].
*   $\lambda_{\text{SSIM}}$: Weight for SSIM loss [S1].
*   $\lambda_o$: Opacity regularization weight [S1].
*   $\lambda_{\Sigma}$: Covariance regularization weight [S1].
*   $\text{eig}_j(\Sigma_i)$: Eigenvalues of the covariance matrix $\Sigma_i$ [S1].

**2. Position Update with Noise**
Primitive positions are updated using gradient descent augmented with opacity-scaled noise [S1]:

$$
\mu \leftarrow \mu - \lambda_{\text{Ir}} \cdot \nabla_{\mu} \mathcal{L} + \lambda_{\epsilon} \cdot \epsilon
$$

Where the noise term $\epsilon$ is defined as:

$$
\epsilon = \lambda_{\text{Ir}} \cdot \mathcal{B}(o_i; b') \cdot \Sigma_{\eta}
$$

*   $\lambda_{\text{Ir}}$: Learning rate [S1].
*   $\lambda_{\epsilon}$: Noise impact control factor [S1].
*   $\Sigma_{\eta}$: Sampled noise vector [S1].
*   $\mathcal{B}(o_i; b')$: Beta Kernel function scaling noise by opacity [S1].
*   $b'$: Beta Kernel parameter, set to $\ln(25)$ to resemble the fall-off behavior of the original logit function [S1].

**3. Densification and Opacity Adjustment**
When a primitive is cloned $N$ times, the new opacity $o'$ is calculated to preserve the probability distribution [S1]:

$$
o' = 1 - \sqrt[N]{1 - o}
$$

For small regularized opacity $o$, this is approximated via Taylor expansion as $o' \approx \frac{o}{N}$ [S1]. This ensures that the densified distribution $1 - (1 - o' \cdot f(x))^N$ approximates the original $o \cdot f(x)$, maintaining consistency regardless of the kernel $f(x)$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def beta_kernel_scale(opacity, b_prime):
    """Scales noise based on primitive opacity using a Beta Kernel function."""
    return opacity  # Standard opacity scaling as defined by B(o_i; b')

def compute_eigenvalues(matrix):
    """Returns eigenvalues of a covariance matrix."""
    return np.linalg.eigvals(matrix)

def kernel_agnostic_mcmc_step(primitives, learning_rate, lambda_ssim, lambda_o, lambda_sigma, lambda_epsilon, b_prime, target_image):
    """
    Performs one optimization step for Kernel-Agnostic MCMC.
    Args:
        primitives: List of primitive objects with attributes .mu, .Sigma, .o.
        learning_rate: Scalar lambda_Ir.
        lambda_ssim: Weight for SSIM loss.
        lambda_o: Weight for opacity regularization.
        lambda_sigma: Weight for covariance regularization.
        lambda_epsilon: Noise impact factor.
        b_prime: Beta kernel parameter (default ln(25)).
        target_image: Ground truth image tensor.
    Returns:
        Updated primitives.
    """
    # 1. Compute Rendering Losses
    rendered_image = render_scene(primitives)  # Standard differentiable rasterization
    loss_l1 = np.mean(np.abs(rendered_image - target_image))
    loss_ssim = compute_ssim(rendered_image, target_image)  # Standard SSIM metric

    # 2. Compute Regularization Terms
    reg_opacity = sum(abs(prim.o) for prim in primitives)
    reg_covariance = 0.0
    for prim in primitives:
        eigenvalues = compute_eigenvalues(prim.Sigma)
        reg_covariance += sum(math.sqrt(abs(eig)) for eig in eigenvalues)

    # 3. Compute Total Loss
    loss = (1 - lambda_ssim) * loss_l1 + lambda_ssim * loss_ssim + \
           lambda_o * reg_opacity + lambda_sigma * reg_covariance

    # 4. Compute Gradients per Primitive
    # Gradients are computed via automatic differentiation over the loss
    loss.backward()

    # 5. Update Positions with Noise
    for prim in primitives:
        noise_vector = np.random.normal(size=prim.mu.shape)
        beta_scale = beta_kernel_scale(prim.o, b_prime)
        epsilon = learning_rate * beta_scale * noise_vector
        prim.mu = prim.mu - learning_rate * prim.mu.grad + lambda_epsilon * epsilon

    # 6. Handle Densification (Cloning)
    for prim in primitives:
        if prim.o < pruning_threshold:  # Threshold determined by MCMC criteria
            n_clones = determine_clone_count(prim)  # Determined by multinomial sampling
            new_opacity = 1 - math.pow(1 - prim.o, 1 / n_clones)
            for _ in range(n_clones):
                clone_mu = prim.mu + np.random.normal(size=prim.mu.shape) * 0.01
                primitives.append(Primitive(mu=clone_mu, Sigma=prim.Sigma, o=new_opacity))

    return primitives
```

### Edge Cases and Pitfalls
*   **Opacity Regularization:** The method relies on keeping opacity $o$ small to justify the Taylor expansion approximation $o' \approx o/N$ [S1]. The opacity regularizer ensures the error term $\mathcal{O}(o^2)$ becomes negligible during optimization [S1].
*   **Kernel Independence:** The method is designed to be kernel-agnostic [S1]. The validity of the opacity adjustment formula holds regardless of the splatting kernel $f(x)$ [S1].
*   **Noise Scaling:** The Beta Kernel parameter $b' = \ln(25)$ is critical for matching the fall-off behavior of the original logit function [S1].

## Operating characteristics
*   **Time Complexity:** The addition of regularization terms and noise sampling increases per-step computational cost compared to standard 3DGS [S1]. The opacity adjustment and cloning logic add overhead during densification steps [S1].
*   **Memory Complexity:** Similar to 3DGS, but the probabilistic respawn mechanism may lead to more stable memory usage by preventing excessive accumulation of "dead" primitives [S1].
*   **Strengths:**
    *   **Kernel Agnostic:** Works with various splatting kernels, not just Gaussians [S1].
    *   **Stable Densification:** Preserves the underlying probability distribution during cloning, reducing artifacts [S1].
    *   **Exploration:** Noise term encourages exploration, preventing local minima [S1].
*   **Limitations:**
    *   **Hyperparameter Sensitivity:** Requires tuning of $\lambda_o$, $\lambda_{\Sigma}$, $\lambda_{\epsilon}$, and $b'$ [S1].
    *   **Approximation Error:** Relies on small opacity assumption for densification accuracy [S1].

## Background
Kernel-Agnostic MCMC was introduced in the context of Deformable Beta Splatting, reinterpreting the optimization process of 3D Gaussian Splatting as an MCMC sampling problem [S1]. It addresses limitations in heuristic-based densification strategies by providing a mathematically grounded approach to primitive lifecycle management [S1]. The method was presented in the paper "Deformable Beta Splatting" [S1].

## Sources
[S1] Deformable Beta Splatting, https://doi.org/10.1145/3721238.3730716, fetched 2026-11-08
