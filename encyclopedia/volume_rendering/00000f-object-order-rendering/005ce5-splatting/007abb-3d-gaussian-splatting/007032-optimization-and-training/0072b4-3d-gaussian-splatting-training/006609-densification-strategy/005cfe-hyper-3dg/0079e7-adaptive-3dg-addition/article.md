# Adaptive 3DG Addition

Also called: Adaptive 3D Gaussian Addition

## Overview
Adaptive 3DG Addition is a densification strategy that handles emerging objects, such as transient phenomena or new persistent entities, in streaming 3D Gaussian Splatting pipelines by spawning frame-specific 3D Gaussians in high-gradient regions [S1]. It distinguishes itself from static densification methods by operating within a two-stage training pipeline where additional Gaussians are optimized only for the current timestep and discarded thereafter, as they are not propagated to the next timestep [S1].

## How it works
**Inputs and Outputs:**
The method takes transformed 3D Gaussians from the previous timestep or Stage 1 initialization, accumulated view-space positional gradients, and hyperparameters $\tau_{grad}$ and $\tau_\alpha$ as inputs [S1]. It outputs a set of additional 3D Gaussians optimized for the current frame, which are rendered alongside transformed Gaussians but are not propagated to the next timestep [S1].

**Data Structures:**
Not given in the sources. Standard 3D Gaussian representation includes position $\mu \in \mathbb{R}^3$, covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (or rotation $q \in \mathbb{R}^4$ and scaling $s \in \mathbb{R}^3$), Spherical Harmonics coefficients $C$, and opacity $\alpha \in [0, 1]$ [G].

**Parameters:**
* $\tau_{grad} = 0.00015$: Threshold for view-space position gradients to identify under-reconstructed regions [S1].
* $\tau_\alpha = 0.01$: Opacity threshold for pruning additional Gaussians [S1].
* Scaling factor $k = 0.8$: Factor applied to the scaling of spawned Gaussians to mimic the 'split' operation [S1].

**Steps:**
1. **Gradient Tracking (Stage 1):** During the final training epoch of Stage 1, track the view-space positional gradients for all 3D Gaussians [S1]. Compute the average magnitude of these gradients for each Gaussian [S1].
2. **Initial Spawn (End of Stage 1):** Select all 3D Gaussians where the average view-space position gradient magnitude exceeds $\tau_{grad}$ [S1]. For each selected Gaussian $i$ with mean $\mu_i$ and covariance $\Sigma_i$:
    * Sample a new position $X$ from a normal distribution: $X \sim \mathcal{N}(\mu_i, 2\Sigma_i)$ [S1].
    * Initialize the new Gaussian's SH coefficients $C_{new}$ and scaling $s_{new}$ by deriving them from the parent Gaussian $i$ [S1].
    * Set the rotation $q_{new}$ to the identity quaternion $[1, 0, 0, 0]$ [S1].
    * Initialize the opacity $\alpha_{new} = 0.1$ [S1].
    * Optimize these additional Gaussians using the standard loss function (Eq. 6 in [S1]) [S1]. During this optimization, only the parameters of the *additional* Gaussians are updated; the transformed Gaussians remain fixed [S1].
3. **Adaptive Quantity Control (Stage 2):** At the end of each training epoch in Stage 2:
    * Identify 3D Gaussians (both transformed and additional) with view-space position gradients exceeding $\tau_{grad}$ [S1].
    * For each identified Gaussian $i$:
        * Spawn new additional Gaussians nearby [S1].
        * Inherit rotation $q_{new}$ and SH coefficients $C_{new}$ from the parent Gaussian $i$ [S1].
        * Set the scaling $s_{new} = 0.8 \times s_i$ (80% of the original scaling) [S1].
        * Initialize opacity $\alpha_{new} = 0.1$ [S1].
    * **Pruning:** Discard any additional 3D Gaussians whose opacity $\alpha_{new}$ falls below $\tau_\alpha = 0.01$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class Gaussian:
    def __init__(self, mu, covariance, rotation, scaling, sh, opacity, gid):
        self.mu = mu
        self.covariance = covariance
        self.rotation = rotation
        self.scaling = scaling
        self.sh = sh
        self.opacity = opacity
        self.id = gid

def cholesky_decompose(A):
    """Cholesky decomposition for a 3x3 positive-definite matrix A."""
    L = [[0.0]*3 for _ in range(3)]
    for i in range(3):
        for j in range(i+1):
            s = sum(L[i][k]*L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - s
                L[i][j] = math.sqrt(max(val, 1e-8))
            else:
                L[i][j] = (A[i][j] - s) / L[j][j] if L[j][j] != 0 else 0.0
    return L

def randn_vector(dim):
    """Generate a vector of standard normal random numbers."""
    return [random.gauss(0.0, 1.0) for _ in range(dim)]

def adaptive_3dg_addition(transformed_gaussians, stage, gradients, tau_grad, tau_alpha):
    """
    Implements the Adaptive 3DG Addition strategy.
    
    Args:
        transformed_gaussians: List of Gaussian objects from previous stage/timestep.
        stage: Integer, 1 or 2.
        gradients: Dictionary mapping gaussian_id to average view-space position gradient magnitude.
        tau_grad: Float, gradient threshold (0.00015).
        tau_alpha: Float, opacity threshold (0.01).
        
    Returns:
        List of additional Gaussian objects for the current frame.
    """
    additional_gaussians = []
    next_id = 1000
    
    for g in transformed_gaussians:
        if gradients.get(g.id, 0.0) > tau_grad:
            if stage == 1:
                # Sample position from N(mu, 2*Sigma)
                cov_2x = [[2*g.covariance[k][l] for l in range(3)] for k in range(3)]
                L = cholesky_decompose(cov_2x)
                z = randn_vector(3)
                new_mu = [g.mu[i] + sum(L[i][j]*z[j] for j in range(3)) for i in range(3)]
                
                new_g = Gaussian(
                    mu=new_mu,
                    covariance=g.covariance,
                    rotation=[1.0, 0.0, 0.0, 0.0],
                    scaling=g.scaling.copy(),
                    sh=g.sh.copy(),
                    opacity=0.1,
                    gid=next_id
                )
                next_id += 1
                additional_gaussians.append(new_g)
                
            elif stage == 2:
                # Spawn nearby using similar Gaussian sampling [G]
                cov_2x = [[2*g.covariance[k][l] for l in range(3)] for k in range(3)]
                L = cholesky_decompose(cov_2x)
                z = randn_vector(3)
                new_mu = [g.mu[i] + sum(L[i][j]*z[j] for j in range(3)) for i in range(3)]
                
                new_g = Gaussian(
                    mu=new_mu,
                    covariance=g.covariance,
                    rotation=g.rotation.copy(),
                    scaling=[s * 0.8 for s in g.scaling],
                    sh=g.sh.copy(),
                    opacity=0.1,
                    gid=next_id
                )
                next_id += 1
                additional_gaussians.append(new_g)

    # [G] Optimization step: Update additional Gaussians using Eq. 6 loss from [S1].
    # Transformed Gaussians remain fixed. Additional Gaussians' opacity may change.
    
    # Pruning in Stage 2
    if stage == 2:
        additional_gaussians = [g for g in additional_gaussians if g.opacity >= tau_alpha]
        
    return additional_gaussians
```

**Edge Cases and Pitfalls:**
* **Opacity Collapse:** Improper initialization of SH coefficients and scaling can cause the optimizer to prefer reducing opacity over adjusting geometry, causing additional Gaussians to become transparent and fail to capture emerging objects [S1]. Mitigated by deriving SH/scaling from parents and setting opacity to 0.1 [S1].
* **Local Minima:** The adaptive strategy helps guard against local minima by introducing new Gaussians in under-reconstructed regions [S1].
* **Unbounded Growth:** Without the opacity threshold $\tau_\alpha$, the number of additional Gaussians could grow uncontrollably [S1].

## Operating characteristics
* **Time Complexity:** The strategy adds overhead proportional to the number of high-gradient Gaussians [S1].
* **Memory Complexity:** Only the parameters of the Neural Transformation Cache (NTC) and the additional 3D Gaussians for the current frame need to be stored or optimized, not all 3D Gaussians for subsequent timesteps [S1].
* **Strengths:** Effectively handles emerging objects (transient or new persistent) that are not present in the initial model [S1]. Additional Gaussians are not propagated to the next timestep, and low-opacity ones are pruned to control quantity [S1].
* **Limitations:** Requires tracking view-space positional gradients, which adds computational cost during training [S1]. The strategy is specific to the streaming/two-stage pipeline context [S1].
* **When to use:** When rendering streaming free-viewpoint videos with dynamic or emerging content where static densification is insufficient or leads to excessive memory usage [S1].

## Background
Adaptive 3DG Addition was introduced in the paper "3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos" [S1]. It is part of a two-stage pipeline that includes a Neural Transformation Cache (NTC) to model 3D Gaussian transformations over time [S1]. The method addresses the challenge of maintaining high-quality rendering for dynamic scenes without storing the full history of all Gaussians [S1].

## Sources
[S1] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
