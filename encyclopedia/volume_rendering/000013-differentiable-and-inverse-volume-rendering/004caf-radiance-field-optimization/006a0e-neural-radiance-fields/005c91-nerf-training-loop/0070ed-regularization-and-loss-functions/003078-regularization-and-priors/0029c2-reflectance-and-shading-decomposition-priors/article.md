# Reflectance and Shading Decomposition Priors

Also called: Intrinsic Priors, Mean Reflectance Regularization, Shading Smoothness

## Overview
This method decomposes the rendered radiance of a neural radiance field (NeRF) into intrinsic components: reflectance, representing inherent surface material properties independent of illumination, and shading, representing the brightness reflected from a point to the viewpoint [S1]. It resolves the scale ambiguity between shading and reflectance (where scaling reflectance by $k$ and shading by $1/k$ leaves the observed image unchanged) by constraining reflectance magnitude and enforcing shading smoothness [S1].

## How it works
The method augments the standard training objective with terms derived from intrinsic image decomposition theory [S1]. It operates on per-sample tensors predicted by the NeRF backbone [S1].

### Inputs and Outputs
*   **Inputs:** Predicted reflectance $\mathbf{R}$, predicted shading $\mathbf{S}$, surface normals $\mathbf{N}$, 3D coordinates of sampled points $\mathbf{P}$, and the target average reflectance magnitude $\beta_{avg,r}$ [S1].
*   **Outputs:** Regularization loss terms $\mathcal{L}_{mean,r}$, $\mathcal{L}_s$, and $\mathcal{L}_{sn}$ added to the total training loss [S1].

### Data Structures
The method operates on batched tensors or lists [S1]:
*   $\mathbf{R}(\mathbf{r})$: Reflectance vector (RGB) for sample $\mathbf{r}$ [S1].
*   $\mathbf{S}(\mathbf{r})$: Shading scalar for sample $\mathbf{r}$ [S1].
*   $\mathbf{N}(\mathbf{r})$: Surface normal vector for sample $\mathbf{r}$ [S1].
*   $\mathbf{P}(\mathbf{r})$: 3D position vector for sample $\mathbf{r}$ [S1].
*   $\mathcal{R}$: Set of samples used in the current optimization step [S1].

### Formulas and Parameters
The total training loss is formulated as [S1]:
$$
\mathcal{L}_{train} = \lambda_0 \mathcal{L} + \lambda_1 \mathcal{L}_d + \lambda_2 \mathcal{L}_{mean,r} + \lambda_3 \mathcal{L}_{chro} + \lambda_4 \mathcal{L}_{rs} + \lambda_5 \mathcal{L}_{nrs} + \lambda_6 \mathcal{L}_s + \lambda_7 \mathcal{L}_{sn}
$$
where $\mathcal{L}$ is the photometric loss, $\mathcal{L}_d$ is a depth loss, and all $\lambda_i$ are adjustable weights [S1]. The specific reflectance and shading priors are:

1.  **Mean Reflectance Regularization ($\mathcal{L}_{mean,r}$):** Constrains the maximum reflectance value across RGB channels to a target average brightness $\beta_{avg,r}$ to prevent unreasonable brightness changes and resolve scale ambiguity [S1].
    $$
    \mathcal{L}_{mean,r} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \left| \max(\mathbf{R}(\mathbf{r})) - \beta_{avg,r} \right|
    $$
    *   $\max(\mathbf{R}(\mathbf{r}))$: The highest value among the R, G, B channels of reflectance at $\mathbf{r}$ [S1].
    *   $\beta_{avg,r}$: Hyperparameter for average reflectance magnitude. Typical value: $0.6$ [S1].

2.  **Shading Smoothness Loss ($\mathcal{L}_s$):** Defined as the variance of shading values for all samples in a single batch, encouraging smooth illumination transitions [S1].
    $$
    \mathcal{L}_s = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \left( \mathbf{S}(\mathbf{r}) - \mu_S \right)^2, \quad \mu_S = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \mathbf{S}(\mathbf{r})
    $$

3.  **Shading-Normal Consistency Loss ($\mathcal{L}_{sn}$):** Enforces consistency between shading variations and surface normals, weighted by cosine similarity and spatial distance [S1].
    $$
    \mathcal{L}_{sn} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \omega_n(\mathbf{r}, \mathbf{r}') \cdot |\mathbf{S}(\mathbf{r}) - \mathbf{S}(\mathbf{r}')| \cdot (1 - \tanh(\text{Dis}(\mathbf{r}, \mathbf{r}')))
    $$
    *   $\omega_n(\mathbf{r}, \mathbf{r}')$: Cosine similarity between the spatial positions $\mathbf{r}$ and $\mathbf{r}'$ [S1].
    *   $\text{Dis}(\mathbf{r}, \mathbf{r}')$: Euclidean distance between the 3D positions of samples $\mathbf{r}$ and $\mathbf{r}'$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_intrinsic_priors(R, S, N, P, beta_avg_r=0.6):
    """
    Computes reflectance and shading decomposition priors.
    
    Args:
        R: List of (r, g, b) reflectance vectors.
        S: List of shading scalars.
        N: List of (nx, ny, nz) surface normals.
        P: List of (x, y, z) 3D coordinates.
        beta_avg_r: Float, target max reflectance value (typically 0.6).
        
    Returns:
        dict: Loss components {L_mean_r, L_s, L_sn}.
    """
    n = len(R)
    
    # 1. Mean Reflectance Regularization
    max_r = [max(r) for r in R]
    l_mean_r = sum(abs(m - beta_avg_r) for m in max_r) / n
    
    # 2. Shading Smoothness Loss (Population Variance)
    mean_s = sum(S) / n
    l_s = sum((s - mean_s) ** 2 for s in S) / n
    
    # 3. Shading-Normal Consistency Loss (Pairwise)
    # Source formula: (1/|R|) * sum_{r in R} [omega_n * |S(r)-S(r')| * (1 - tanh(Dis))]
    # Implemented as a double loop over all pairs, divided by |R| to match the source divisor.
    total_sn = 0.0
    for i in range(n):
        for j in range(n):
            # Cosine similarity of spatial positions P[i] and P[j]
            dot = P[i][0]*P[j][0] + P[i][1]*P[j][1] + P[i][2]*P[j][2]
            norm_i = math.sqrt(P[i][0]**2 + P[i][1]**2 + P[i][2]**2)
            norm_j = math.sqrt(P[j][0]**2 + P[j][1]**2 + P[j][2]**2)
            omega_n = dot / (norm_i * norm_j) if (norm_i * norm_j) > 1e-8 else 0.0
            
            # Euclidean distance between 3D points
            dis = math.sqrt((P[i][0]-P[j][0])**2 + (P[i][1]-P[j][1])**2 + (P[i][2]-P[j][2])**2)
            
            # Shading difference and distance weight
            s_diff = abs(S[i] - S[j])
            dist_weight = 1.0 - math.tanh(dis)
            
            total_sn += omega_n * s_diff * dist_weight
    
    l_sn = total_sn / n  # Divides by |R| as per source formula
    
    return {"L_mean_r": l_mean_r, "L_s": l_s, "L_sn": l_sn}
```

### Edge Cases and Pitfalls
*   **Scale Ambiguity:** Scaling reflectance by $k$ and shading by $1/k$ yields the same observed image; the mean reflectance regularization anchors the reflectance magnitude to resolve this [S1].
*   **Sampling Sparsity:** Segmented sampling strategies may leave object areas with sparse sampling points compared to the background scene, requiring careful handling to avoid missing details [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. The pairwise formulation of $\mathcal{L}_{sn}$ implies $O(N^2)$ scaling with batch size [G].
*   **Memory Complexity:** Not given in the sources [S1]. Storing pairwise terms for $\mathcal{L}_{sn}$ requires $O(N^2)$ memory [G].
*   **Strengths:** Improves physical plausibility of decomposed intrinsic images; enables consistent object insertion and relighting by decoupling material and illumination [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When the goal is intrinsic image decomposition, relighting, or object insertion in NeRFs [S1].
*   **When not to use:** When only novel view synthesis is needed without decomposition; when computational resources are limited and $O(N^2)$ losses are prohibitive [G].

## Background
This method originates from the work on "Relighting Scenes With Object Insertions in Neural Radiance Fields" [S1]. It adapts traditional intrinsic image decomposition priors (reflectance chromaticity, sparsity, non-local sparsity, mean reflectance, shading smoothness, shading-normal consistency) to the NeRF framework [S1]. The approach allows for the separation of scene and object intrinsic NeRFs, facilitating the insertion of objects into scenes with consistent lighting [S1].

## Sources
[S1] Relighting Scenes With Object Insertions in Neural Radiance Fields, https://doi.org/10.1109/TCSVT.2025.3535599, fetched 2026-10-29
