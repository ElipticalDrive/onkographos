# Reflectance and Shading Decomposition Priors

Also called: Intrinsic Priors, Mean Reflectance Regularization, Shading Smoothness

## Overview
Reflectance and Shading Decomposition Priors enforce physical plausibility in neural radiance fields by decoupling the observed radiance into material reflectance (intrinsic to the surface) and shading (dependent on illumination and viewpoint) [S1]. This method solves the problem of unrealistic brightness variations and noise in learned scenes, particularly when inserting new objects into existing environments, by ensuring that reflectance remains consistent across scenes and shading varies smoothly [S1].

## How it works
The method augments a differentiable volume rendering training loop with specific regularization terms that constrain the learned reflectance and shading fields [S1].

### Inputs and Outputs
*   **Inputs:** Camera poses, viewing directions, target RGB images, surface normals, and hyperparameters $\beta_{avg,r}$ and $\lambda_0 \dots \lambda_7$ [S1].
*   **Outputs:** Rendered RGB images, decomposed reflectance field $\mathbf{R}(\mathbf{x}) \in \mathbb{R}^3$, and decomposed shading field $\mathbf{S}(\mathbf{x}) \in \mathbb{R}^3$ [S1].

### Data Structures
The neural network outputs two additional 3-channel vectors per sampled point alongside density: reflectance $\mathbf{R}(\mathbf{x})$ and shading $\mathbf{S}(\mathbf{x})$ [S1].

### Numbered Steps
1. **Sample Points:** For each training ray, sample $N$ points $\mathbf{x}_i$ along the ray segment [G].
2. **Network Forward Pass:** Query the neural network at each $\mathbf{x}_i$ to obtain density $\sigma_i$, reflectance $\mathbf{R}_i$, and shading $\mathbf{S}_i$ [G].
3. **Render Image:** Perform standard volume rendering integration to produce the predicted image $\hat{I}$ from $\sigma_i$ and the composite radiance [G].
4. **Compute Losses:** Calculate the individual regularization losses defined below [S1].
5. **Aggregate Loss:** Sum all loss terms weighted by $\lambda$ to obtain $\mathcal{L}_{train}$ [S1].
6. **Backpropagate:** Update network parameters using $\mathcal{L}_{train}$ [G].

### Formulas and Definitions

**1. Mean Reflectance Regularization ($\mathcal{L}_{mean,r}$)**
This term prevents unreasonable brightness changes in reflectance by constraining the maximum channel value of reflectance to a target average [S1].

$$
\mathcal{L}_{mean,r} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \left| (\mathbf{R}(\mathbf{r}).\max) - \beta_{avg,r} \right|
$$

*   $\mathcal{R}$: The set of all sampled points in the current batch [S1].
*   $\mathbf{R}(\mathbf{r}).\max$: The maximum value among the three RGB channels of the reflectance vector at point $\mathbf{r}$ [S1].
*   $\beta_{avg,r}$: Hyperparameter representing the target average maximum reflectance [S1].
*   **Typical Value:** $\beta_{avg,r} = 0.6$ for most scenes [S1].

**2. Shading Smoothness Loss ($\mathcal{L}_s$)**
This term encourages spatial smoothness in the shading field, assuming that illumination changes gradually across the scene [S1].

$$
\mathcal{L}_s = \text{Var}(\{\mathbf{S}(\mathbf{r}) \mid \mathbf{r} \in \mathcal{R}\})
$$

*   $\text{Var}$: The variance of the shading values for all points in a single batch [S1].

**3. Shading-Normal Consistency Loss ($\mathcal{L}_{sn}$)**
This term enforces consistency between the shading field and the surface normals, leveraging the physical correlation between geometry and illumination [S1].

$$
\mathcal{L}_{sn} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \omega_n(\mathbf{r}, \mathbf{r}') \cdot |\mathbf{S}(\mathbf{r}) - \mathbf{S}(\mathbf{r}')| \cdot (1 - \tanh(\text{Dis}(\mathbf{r}, \mathbf{r}')))
$$

*   $\mathbf{r}, \mathbf{r}'$: A point and its spatial neighbors [S1].
*   $\omega_n(\mathbf{r}, \mathbf{r}')$: Cosine similarity between the surface normals at $\mathbf{r}$ and $\mathbf{r}'$ [S1].
*   $\text{Dis}(\mathbf{r}, \mathbf{r}')$: Euclidean distance between the 3D points $\mathbf{r}$ and $\mathbf{r}'$ [S1].
*   $|\mathbf{S}(\mathbf{r}) - \mathbf{S}(\mathbf{r}')|$: Magnitude of the difference between shading vectors [S1].

**4. Total Training Loss ($\mathcal{L}_{train}$)**
The final loss combines the standard photometric loss ($\mathcal{L}$), depth loss ($\mathcal{L}_d$), chromaticity loss ($\mathcal{L}_{chro}$), reflectance sparsity ($\mathcal{L}_{rs}$), non-local sparsity ($\mathcal{L}_{nrs}$), shading smoothness ($\mathcal{L}_s$), and shading-normal consistency ($\mathcal{L}_{sn}$) [S1].

$$
\mathcal{L}_{train} = \lambda_0 \mathcal{L} + \lambda_1 \mathcal{L}_d + \lambda_2 \mathcal{L}_{mean,r} + \lambda_3 \mathcal{L}_{chro} + \lambda_4 \mathcal{L}_{rs} + \lambda_5 \mathcal{L}_{nrs} + \lambda_6 \mathcal{L}_s + \lambda_7 \mathcal{L}_{sn}
$$

*   $\lambda_0 \dots \lambda_7$: Adjustable weights for each loss term [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a))

def cosine_similarity(a, b):
    return dot(a, b) / (norm(a) * norm(b) + 1e-8)

def find_neighbors(points, idx, max_dist):
    neighbors = []
    p = points[idx]
    for j, q in enumerate(points):
        dist = math.sqrt(sum((p[k] - q[k])**2 for k in range(3)))
        if dist < max_dist and dist > 0:
            neighbors.append((j, dist))
    return neighbors

def compute_intrinsic_priors_loss(points, normals, reflectance, shading, beta_avg_r=0.6, max_neighbor_dist=0.05):
    """
    Computes the Reflectance and Shading Decomposition Priors losses.
    Args:
        points: List of 3D coordinates [N, 3]
        normals: List of normal vectors [N, 3]
        reflectance: List of reflectance vectors [N, 3]
        shading: List of shading vectors [N, 3]
        beta_avg_r: Target mean reflectance maximum value
        max_neighbor_dist: Distance threshold for neighbor search [G]
    Returns:
        dict: Dictionary containing individual loss terms
    """
    N = len(points)
    
    # 1. Mean Reflectance Regularization
    r_max = [max(r) for r in reflectance]
    l_mean_r = sum(abs(val - beta_avg_r) for val in r_max) / N
    
    # 2. Shading Smoothness Loss
    # Variance of all shading components across the batch
    all_shading_vals = [s for r in shading for s in r]
    mean_s = sum(all_shading_vals) / len(all_shading_vals)
    l_s = sum((val - mean_s)**2 for val in all_shading_vals) / len(all_shading_vals)
    
    # 3. Shading-Normal Consistency Loss
    l_sn_sum = 0.0
    for i in range(N):
        n_i = normals[i]
        s_i = shading[i]
        neighbors = find_neighbors(points, i, max_neighbor_dist)
        for j, dis in neighbors:
            n_j = normals[j]
            s_j = shading[j]
            omega_n = cosine_similarity(n_i, n_j)
            s_diff = norm([s_i[k] - s_j[k] for k in range(3)])
            tanh_term = 1.0 - math.tanh(dis)
            l_sn_sum += omega_n * s_diff * tanh_term
            
    l_sn = l_sn_sum / N
    
    return {
        "l_mean_r": l_mean_r,
        "l_s": l_s,
        "l_sn": l_sn
    }
```

### Edge Cases and Pitfalls
*   **Scale Ambiguity:** There is a fundamental scale ambiguity between shading and reflectance; scaling reflectance by $k$ and shading by $1/k$ yields the same observed image [S1]. The Mean Reflectance Regularization ($\mathcal{L}_{mean,r}$) is specifically introduced to overcome this by constraining the reflectance magnitude, ensuring that inserted objects match the brightness level of the scene shading [S1].
*   **Sampling Sparsity:** In scenes with large backgrounds and small objects, sampling points on objects may be sparse, leading to missing details or noise in the decomposition [S1]. Segmented sampling strategies may be required to ensure adequate coverage of object surfaces [S1].
*   **Hyperparameter Sensitivity:** The value of $\beta_{avg,r}$ is critical [S1]. While $0.6$ is suggested for most scenes, it may need adjustment for scenes with significantly different average brightness levels [S1].

## Operating characteristics
*   **Time Complexity:** Adds overhead to the training loop due to the computation of variance and pairwise shading-normal consistency terms [S1]. The pairwise term $\mathcal{L}_{sn}$ can be expensive if computed over all point pairs; it typically requires spatial indexing or neighbor sampling to remain efficient [S1].
*   **Memory Complexity:** Requires storing additional outputs (reflectance and shading fields) from the neural network for each sampled point, increasing memory usage per ray compared to standard NeRF [S1].
*   **Strengths:** Produces smoother normal maps and reduces noise in complex scenes [S1]. Enables realistic object insertion by maintaining consistent shading and reflectance levels across scene boundaries [S1].
*   **Limitations:** Relies on the assumption that shading is smooth and reflectance is sparse, which may not hold for highly textured or dynamically lit scenes [S1]. The scale ambiguity requires careful tuning of the mean reflectance prior [S1].

## Background
Reflectance and Shading Decomposition Priors originate from the field of intrinsic image decomposition, where the goal is to separate an image into reflectance (material properties) and shading (illumination) components [S1]. This concept was adapted for Neural Radiance Fields (NeRF) in the paper "Relighting Scenes With Object Insertions in Neural Radiance Fields" (2025) to improve the realism of novel view synthesis and object insertion tasks [S1]. The method builds upon traditional intrinsic image priors such as chromaticity, sparsity, and non-local sparsity, integrating them into the differentiable rendering pipeline [S1].

## Sources
[S1] Relighting Scenes With Object Insertions in Neural Radiance Fields, https://doi.org/10.1109/TCSVT.2025.3535599, fetched 2026-10-29
