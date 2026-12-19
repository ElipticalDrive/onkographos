# Gaussian Splitting and Pruning

Also called: Deterministic splitting, Splitting Gaussians

## Overview
Gaussian Splitting and Pruning is a deterministic density control method for 3D Gaussian Splatting that modifies the number of Gaussian primitives based on statistical criteria derived from reconstruction loss and opacity weights [S1, unofficial]. Unlike the heuristic gradient-based densification in [Density Control and Densification](5337-density-control-and-densification.md), which relies on accumulated view-space positional gradients, this method evaluates the actual contribution of each Gaussian to the rendering error [S1, unofficial]. It solves the problem of inhomogeneous reconstruction and excessive primitive counts by splitting Gaussians with high reconstruction responsibility and pruning those with minimal contribution, thereby improving detail in under-reconstructed regions while reducing noise [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- Set of $N$ 3D Gaussians $\mathcal{G} = \{g_i\}_{i=1}^N$, where each $g_i$ has position $\mathbf{p}_i$, covariance $\mathbf{\Sigma}_i$, opacity weight $\lambda_i$, and color $c_i$ [S1, unofficial].
- A random batch of rays $\mathcal{R}$ (typically $\approx 5\%$ of the training dataset) [S1, unofficial].
- Per-ray loss values $L_j$ for each ray $j \in \mathcal{R}$ [S1, unofficial].
- Per-ray blending weights $w_{i,j}$ for each Gaussian $i$ contributing to ray $j$ [S1, unofficial].

**Outputs:**
- Updated set of Gaussians $\mathcal{G}'$ with modified counts, positions, covariances, weights, and colors [S1, unofficial].

**Data Structures:**
- Each Gaussian $g_i$ stores:
  - $\mathbf{p}_i \in \mathbb{R}^3$: Position [S1, unofficial].
  - $\mathbf{\Sigma}_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix, decomposed into eigenvalues $\sigma_1 \ge \sigma_2 \ge \sigma_3$ and eigenvectors $\vec{v}_1, \vec{v}_2, \vec{v}_3$ [G].
  - $\lambda_i \in \mathbb{R}$: Opacity weight (stored as log-weight $\log(\lambda_i)$ for optimization) [S1, unofficial].
  - $c_i \in \mathbb{R}^3$: Color (stored as inverse-sigmoid value $\sigma^{-1}(c_i)$ for optimization) [S1, unofficial].

**Steps:**

1. **Compute Opacity Statistics:**
   Calculate the mean $\mu_\lambda$ and standard deviation $\sigma_\lambda$ of the opacity weights $\lambda_i$ across all $N$ Gaussians [S1, unofficial].

2. **Pruning (Remove Minimal Contributors):**
   Identify Gaussians to remove based on their opacity weights [S1, unofficial]. A Gaussian $g_i$ is removed if:
   $$ \lambda_i \leq \mu_\lambda - z_\lambda \sigma_\lambda $$
   where $z_\lambda$ is a z-score threshold, typically set to 2 [S1, unofficial].

3. **Compute Loss Statistics:**
   For the batch of $M$ rays $\mathcal{R}$:
   a. Compute the per-ray loss $L_j$ for each ray $j$ [S1, unofficial].
   b. Obtain the set of computed weights $w_{i,j}$ for all Gaussians $i$ contributing to each ray $j$ [S1, unofficial].
   c. Estimate the average loss associated with each Gaussian $i$ over the batch:
      $$ \bar{l}_i = \frac{1}{M} \sum_{j=1}^M L_j \cdot w_{i,j} $$
   d. Calculate the mean $\mu_{\bar{l}}$ and standard deviation $\sigma_{\bar{l}}$ of these average losses $\bar{l}_i$ [S1, unofficial].

4. **Splitting (Refine High-Responsibility Gaussians):**
   Identify Gaussians to split based on their average loss [S1, unofficial]. A Gaussian $g_i$ is selected for splitting if:
   $$ \bar{l}_i \geq \mu_{\bar{l}} + z_{\bar{l}} \sigma_{\bar{l}} $$
   where $z_{\bar{l}}$ is a z-score threshold, typically set to 1 [S1, unofficial].

5. **Execute Split:**
   For each selected Gaussian $g_i$ with mean $\mu$, dominant eigenvalue $\sigma_1$, and dominant eigenvector $\vec{v}_1$:
   a. **Generate New Means:** Create two new means $\mu_a$ and $\mu_b$ by shifting the original mean in opposite directions along the dominant eigenvector, scaled by the half-normal distribution factor:
      $$ \mu_{a,b} = \mu \pm \sigma_1 \vec{v}_1 \sqrt{\frac{2}{\pi}} $$
      The scaling factor $\sqrt{\frac{2}{\pi}} \approx 0.8$ [S1, unofficial].
   b. **Set New Covariances:** Create two new Gaussians with identical covariance matrices reconstructed from the original eigenvalues and eigenvectors, but with the dominant eigenvalue scaled down:
      $$ \sigma_{1_{a,b}} = \sigma_1 \sqrt{1 - \frac{2}{\pi}} $$
      The scaling factor $\sqrt{1 - \frac{2}{\pi}} \approx 0.6$ [S1, unofficial]. The other eigenvalues $\sigma_2, \sigma_3$ remain unchanged [S1, unofficial].
   c. **Replicate Weights and Colors:** Copy the initial weight $\lambda$ and color $c$ to the new Gaussians, adding noise in the unconstrained parameterization space to avoid coupled gradients:
      $$ \log(\lambda_{a,b}) = \log(\lambda) + \mathcal{N}(0, \epsilon_w) $$
      $$ \sigma^{-1}(c_{a,b}) = \sigma^{-1}(c) + \mathcal{N}(0, \epsilon_c) $$
      where $\epsilon_w = 0.1$ and $\epsilon_c = 0.1$, and $\mathcal{N}(0, \epsilon)$ denotes Gaussian noise with mean 0 and standard deviation $\epsilon$ [S1, unofficial].
   d. **Remove Original:** Remove the original Gaussian $g_i$ from the set [S1, unofficial].

6. **Repeat Optimization:**
   After splitting and pruning, resume the optimization process (gradient descent) on the updated set of Gaussians [S1, unofficial].

**Parameters:**
- $z_\lambda$: Z-score threshold for pruning, typically 2 [S1, unofficial].
- $z_{\bar{l}}$: Z-score threshold for splitting, typically 1 [S1, unofficial].
- $\epsilon_w$: Noise standard deviation for log-weights, 0.1 [S1, unofficial].
- $\epsilon_c$: Noise standard deviation for inverse-sigmoid colors, 0.1 [S1, unofficial].
- Split scaling factors: $\sqrt{2/\pi} \approx 0.8$ and $\sqrt{1-2/\pi} \approx 0.6$ based on half-normal distribution properties [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Coupled Gradients:** If noise is not added to the unconstrained parameters (log-weight, inverse-sigmoid color), the split Gaussians may have identical gradients, hindering optimization [S1, unofficial].
- **Convergence Timing:** Splitting is typically performed after the initial model has converged to avoid interfering with the initial coarse optimization [S1, unofficial].
- **Dominant Eigenvalue:** The split direction is along the dominant eigenvector $\vec{v}_1$ [S1, unofficial]. If the covariance is isotropic or nearly so, the split direction may be arbitrary, but the scaling factors still apply [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sigmoid(x):
    """Standard sigmoid activation function."""
    return 1.0 / (1.0 + np.exp(-x))

def gaussian_splitting_and_pruning(gaussians, losses, w_matrix, z_lambda=2.0, z_lbar=1.0, eps_w=0.1, eps_c=0.1):
    """
    Perform deterministic splitting and pruning of 3D Gaussians.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
                   - p: position (3,)
                   - sigma1: dominant eigenvalue (float)
                   - v1: dominant eigenvector (3,)
                   - other_eigenvalues: list of other eigenvalues [sigma2, sigma3]
                   - other_eigenvectors: list of other eigenvectors [v2, v3]
                   - log_lambda: log of opacity weight (float)
                   - inv_sigmoid_c: inverse sigmoid of color (3,)
        losses: Array of per-ray loss values L_j corresponding to rays, shape (M,)
        w_matrix: Array of blending weights w_ij for each Gaussian i and ray j, shape (N, M)
        z_lambda: Z-score threshold for pruning.
        z_lbar: Z-score threshold for splitting.
        eps_w: Noise std for log-weights.
        eps_c: Noise std for inverse-sigmoid colors.
        
    Returns:
        Updated list of Gaussians.
    """
    N = len(gaussians)
    M = len(losses)
    
    # Step 1: Compute Opacity Statistics
    lambdas = np.exp([g.log_lambda for g in gaussians])
    mu_lambda = np.mean(lambdas)
    sigma_lambda = np.std(lambdas)
    
    # Step 2: Pruning
    remove_indices = set()
    for i in range(N):
        if lambdas[i] <= mu_lambda - z_lambda * sigma_lambda:
            remove_indices.add(i)
    
    # Step 3: Compute Loss Statistics
    # avg_losses[i] = (1/M) * sum_j (L_j * w_ij)
    avg_losses = np.sum(losses * w_matrix, axis=1) / M
    
    mu_lbar = np.mean(avg_losses)
    sigma_lbar = np.std(avg_losses)
    
    # Step 4: Splitting
    split_indices = set()
    for i in range(N):
        if i not in remove_indices and avg_losses[i] >= mu_lbar + z_lbar * sigma_lbar:
            split_indices.add(i)
            
    # Step 5: Execute Split
    new_gaussians = []
    sqrt_2_pi = np.sqrt(2 / np.pi)
    sqrt_1_minus_2_pi = np.sqrt(1 - 2 / np.pi)
    
    for i, g in enumerate(gaussians):
        if i in remove_indices:
            continue  # Pruned
            
        if i in split_indices:
            # Split this Gaussian
            # New means
            shift = g.sigma1 * g.v1 * sqrt_2_pi
            mu_a = g.p + shift
            mu_b = g.p - shift
            
            # New covariances (dominant eigenvalue scaled)
            new_sigma1 = g.sigma1 * sqrt_1_minus_2_pi
            
            # Replicate weights and colors with independent noise
            noise_w_a = np.random.normal(0, eps_w)
            noise_w_b = np.random.normal(0, eps_w)
            noise_c_a = np.random.normal(0, eps_c, size=3)
            noise_c_b = np.random.normal(0, eps_c, size=3)
            
            log_lambda_a = g.log_lambda + noise_w_a
            log_lambda_b = g.log_lambda + noise_w_b
            
            inv_sigmoid_c_a = g.inv_sigmoid_c + noise_c_a
            inv_sigmoid_c_b = g.inv_sigmoid_c + noise_c_b
            
            # Create new Gaussian objects
            g_a = Gaussian(
                p=mu_a,
                sigma1=new_sigma1,
                v1=g.v1,
                other_eigenvalues=g.other_eigenvalues,
                other_eigenvectors=g.other_eigenvectors,
                log_lambda=log_lambda_a,
                inv_sigmoid_c=inv_sigmoid_c_a
            )
            g_b = Gaussian(
                p=mu_b,
                sigma1=new_sigma1,
                v1=g.v1,
                other_eigenvalues=g.other_eigenvalues,
                other_eigenvectors=g.other_eigenvectors,
                log_lambda=log_lambda_b,
                inv_sigmoid_c=inv_sigmoid_c_b
            )
            
            new_gaussians.append(g_a)
            new_gaussians.append(g_b)
        else:
            # Keep original
            new_gaussians.append(g)
            
    return new_gaussians

class Gaussian:
    def __init__(self, p, sigma1, v1, other_eigenvalues, other_eigenvectors, log_lambda, inv_sigmoid_c):
        self.p = p
        self.sigma1 = sigma1
        self.v1 = v1
        self.other_eigenvalues = other_eigenvalues
        self.other_eigenvectors = other_eigenvectors
        self.log_lambda = log_lambda
        self.inv_sigmoid_c = inv_sigmoid_c
```

## Subtopics

### [Octree refinement](8792-octree-refinement.md)
Octree refinement is a spatial subdivision technique used to reorder Gaussian splats for progressive rendering. It differs from simple global sorting by enforcing a minimum representation per spatial region, thereby improving background quality at the cost of slight foreground degradation. Choose it when background quality in sparsely captured areas is prioritized over global contribution metrics.

### [Gaussian Pruning and Sampling](9219-gaussian-pruning-and-sampling.md)
Gaussian Pruning and Sampling is a density control strategy that reduces the number of Gaussian primitives by removing those with minimal contribution to the rendered image. It solves the problem of excessive Gaussian counts generated during densification, which increases memory usage and rendering latency without improving visual fidelity. Unlike opacity or size-based pruning, this method evaluates the accumulated blending weights of Gaussians across training views. Choose it to reduce memory and latency while preserving visual fidelity.

### [Blur Split](9237-blur-split.md)
Blur Split is a densification technique that addresses under-reconstruction and blur artifacts in regions with smooth color transitions where gradient-based methods fail. It identifies Gaussians with excessively large maximum contribution areas in screen space and splits them to improve local detail. Unlike standard pruning which removes large Gaussians, Blur Split actively refines them to resolve blurry regions. Choose it to resolve blur artifacts in smooth regions.

### [Spatial Splitting with Error Moments](9561-spatial-splitting-with-error-moments.md)
Spatial Splitting with Error Moments is a deterministic densification technique that replaces high-error parent Gaussians with two child Gaussians to reduce geometric distortion and accelerate optimization. Unlike sibling methods such as Long-Axis Split which align the split plane with the Gaussian's principal axis, this method orients the splitting plane based on the error covariance and first moment, preventing Gaussians from becoming too small too quickly. Choose it to reduce geometric distortion and accelerate optimization.

### [Gaussian Shuffle Split](17122-gaussian-shuffle-split.md)
Gaussian Shuffle Split is a training-free local densification strategy that replaces a single large Gaussian primitive with six smaller sub-Gaussians to facilitate fine-grained detail representation in high-resolution scenes. It addresses the limitation of standard adaptive density control in sparse-view settings where dense perspectives or high-quality details are absent for supervision. Unlike sibling methods that rely on gradient-based splitting or octree structures, this method deterministically expands geometry based on opacity thresholds without requiring additional optimization steps. Choose it for sparse-view high-resolution scenes.

### Feng et al. Gaussian Splitting
Feng et al. propose a new Gaussian splitting algorithm to avoid inhomogeneous 3D Gaussian reconstruction and make the boundary of 3D scenes after removal operations sharper [S2, unofficial]. Choose it when sharper scene boundaries are required after removal operations [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The method requires an additional forward pass to compute per-ray losses and weights for a batch of rays, followed by statistical computations ($O(N)$ for mean/std, $O(M)$ for ray batch) [S1, unofficial]. Splitting and pruning are $O(N)$ operations [S1, unofficial]. The overall cost is dominated by the rendering pass for the loss batch [S1, unofficial].
- **Memory Complexity:** The method operates on the existing set of Gaussians, requiring $O(N)$ memory for primitives and $O(N \cdot M)$ memory for the batch weight matrix [S1, unofficial]. Splitting increases the number of Gaussians, which may require more memory for the final model [S1, unofficial].
- **Performance:** The deterministic approach allows for iterative detail refinement, leading to higher quality reconstructions in under-sampled regions compared to heuristic methods [S1, unofficial]. It effectively reduces noise by pruning low-contribution Gaussians [S1, unofficial].
- **Strengths:** Deterministic and statistically grounded; avoids coupled gradients; improves detail in smooth regions; reduces memory usage by pruning [S1, unofficial].
- **Limitations:** Requires computing per-ray losses and weights, which adds computational overhead [S1, unofficial].
- **When to use:** When high-fidelity reconstruction is needed in under-sampled regions, or when the number of Gaussians needs to be controlled based on actual contribution rather than heuristic gradients [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
Gaussian Splitting and Pruning was introduced as an alternative to the heuristic densification methods in the original 3D Gaussian Splatting paper [33] [S1, unofficial]. It is based on the work described in [S1, unofficial], which proposes a deterministic approach to modifying the number of Gaussians based on statistical criteria [S1, unofficial]. The method aims to address the inhomogeneous reconstruction issues and excessive primitive counts associated with earlier methods [S1, unofficial][S2, unofficial].

## Sources
[S1] Flexible Techniques for Differentiable Rendering with 3D Gaussians, https://doi.org/10.48550/arxiv.2308.14737, fetched 2026-10-26 (unofficial)
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
