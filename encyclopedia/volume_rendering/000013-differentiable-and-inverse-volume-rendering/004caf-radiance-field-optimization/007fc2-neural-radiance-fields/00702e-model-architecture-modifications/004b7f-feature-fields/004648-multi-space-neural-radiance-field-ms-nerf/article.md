# Multi-Space Neural Radiance Field (MS-NeRF)

Also called: MS-Mip-NeRF 360, MS-NeRFB, Multi-space NeRF

## Overview
MS-NeRF addresses the failure of standard single-space Neural Radiance Fields (NeRF) to render reflective and refractive objects, which violate multi-view consistency in Euclidean space and result in blurry or distorted images [S1, S2]. It differs from its siblings by representing the scene as a group of parallel feature fields (sub-spaces) rather than a single radiance field, allowing virtual images to be placed in sub-spaces visible only from specific viewpoints [S1]. This approach serves as a general enhancement module for existing NeRF backbones (MLP-based or grid-based) with minimal computational overhead [S1].

## How it works
MS-NeRF extends the Feature Fields parent method [Parent](12995-feature-fields.md) by replacing the single output layer with a multi-head module that predicts $K$ distinct feature sets per ray sample [S1].

**Inputs and Outputs:**
*   **Input:** Ray $r$, backbone features (position $\mathbf{x}$, direction $\mathbf{d}$).
*   **Output:** Final color $\hat{\mathbf{C}}(r)$.

**Data Structures:**
*   $K$: Hyperparameter for the total number of sub-spaces.
*   $d$: Hyperparameter for the feature dimension of the neural feature field.
*   $\sigma_{ik}$: Density at sample $i$ in sub-space $k$.
*   $\mathbf{f}_{ik}$: Feature vector (dimension $d$) at sample $i$ in sub-space $k$.
*   $\hat{\mathbf{F}}^k$: Accumulated feature map for sub-space $k$ along the ray.
*   $\mathbf{C}^k$: Decoded color for sub-space $k$.
*   $w_k$: Visibility weight for sub-space $k$.

**Numbered Steps:**

1.  **Multi-Head Sampling:** For each sample point $i$ along the ray, the backbone network outputs $K$ pairs of density and feature vectors: $\{\sigma_{ik}, \mathbf{f}_{ik}\}_{k=1}^K$ [S1].
2.  **Ray Integration per Sub-space:** Integrate features along the ray for each sub-space $k$ independently to compute the accumulated feature map $\hat{\mathbf{F}}^k(r)$ [S1]:
    $$ \hat{\mathbf{F}}^k(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_{ik} \delta_i)) \mathbf{f}_{ik} $$
    where $N$ is the number of samples, $\delta_i$ is the distance between samples, and $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_{jk} \delta_j)$ is the accumulated transmittance for sub-space $k$ [S1].
3.  **Decoding and Gating:** Pass the accumulated features $\{\hat{\mathbf{F}}^k\}_{k=1}^K$ through two separate Multi-Layer Perceptrons (MLPs) [S1]:
    *   **Decoder MLP ($\Theta_D$):** Takes $\hat{\mathbf{F}}^k$ as input and outputs RGB color vectors $\mathbf{C}^k$ [S1].
    *   **Gate MLP ($\Theta_G$):** Takes $\hat{\mathbf{F}}^k$ as input and outputs scalar visibility weights $w_k$ [S1].
    $$ \Theta_D\{\hat{\mathbf{F}}^k\} \rightarrow \{\mathbf{C}^k\} $$
    $$ \Theta_G\{\hat{\mathbf{F}}^k\} \rightarrow \{w_k\} $$
4.  **Softmax Weighting:** Apply the softmax function to the weights $\{w_k\}$ to determine the contribution of each sub-space to the final color [S1]:
    $$ \hat{\mathbf{C}}(r) = \sum_{k=1}^{K} \left( \frac{\exp(w_k)}{\sum_{j=1}^{K} \exp(w_j)} \right) \mathbf{C}^k $$
5.  **Rendering:** The resulting $\hat{\mathbf{C}}(r)$ is the final pixel color [G]. No additional loss terms are required compared to vanilla NeRF [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ms_nerf_render(ray_origin, ray_direction, backbone, decoder_mlp, gate_mlp, K, d, N_samples):
    """
    Renders a single ray using the MS-NeRF multi-space module.
    
    Args:
        ray_origin: 3D vector (x, y, z).
        ray_direction: 3D vector (x, y, z).
        backbone: Pre-trained NeRF backbone network returning K densities and features.
        decoder_mlp: MLP Theta_D mapping features to RGB.
        gate_mlp: MLP Theta_G mapping features to visibility weights.
        K: Number of sub-spaces.
        d: Feature dimension.
        N_samples: Number of samples along the ray.
        
    Returns:
        final_color: RGB color vector.
    """
    # 1. Sample points along the ray (standard NeRF sampling)
    t = [i / (N_samples - 1) for i in range(N_samples)]
    positions = [(ray_origin[0] + t[i]*ray_direction[0], 
                  ray_origin[1] + t[i]*ray_direction[1], 
                  ray_origin[2] + t[i]*ray_direction[2]) for i in range(N_samples)]
    directions = ray_direction  # Constant direction for straight rays

    # 2. Backbone forward pass to get K densities and features
    # backbone returns K sets of (sigma, feature_vector)
    # sigma_k shape: (K, N_samples)
    # features_k shape: (K, N_samples, d)
    sigma_k, features_k = backbone(positions, directions)

    accumulated_features = []
    for k in range(K):
        sigma = sigma_k[k]  # (N_samples,)
        features = features_k[k]  # (N_samples, d)

        # Calculate distances between consecutive samples
        deltas = [0.0] * N_samples
        for i in range(1, N_samples):
            dx = positions[i][0] - positions[i-1][0]
            dy = positions[i][1] - positions[i-1][1]
            dz = positions[i][2] - positions[i-1][2]
            deltas[i] = (dx*dx + dy*dy + dz*dz)**0.5
        deltas[0] = deltas[1]  # Fallback for first delta

        # Calculate transmittance T_i for sub-space k
        # T[0] = 1.0
        # T[i] = T[i-1] * exp(-sigma[i-1] * deltas[i-1])
        transmittance = [0.0] * N_samples
        transmittance[0] = 1.0
        for i in range(1, N_samples):
            transmittance[i] = transmittance[i-1] * math.exp(-sigma[i-1] * deltas[i-1])

        # Weighted feature contribution: w_i = T_i * (1 - exp(-sigma_i * delta_i))
        weights = [transmittance[i] * (1.0 - math.exp(-sigma[i] * deltas[i])) for i in range(N_samples)]

        # Sum over samples: F_k = sum_i (weights_i * features_i)
        F_k = [sum(weights[i] * features[i][j] for i in range(N_samples)) for j in range(d)]
        accumulated_features.append(F_k)

    # 3. Decode colors and gate weights
    colors = []
    gate_weights = []
    for k in range(K):
        F_k = accumulated_features[k]
        C_k = decoder_mlp(F_k)  # (3,)
        w_k = gate_mlp(F_k)     # scalar
        colors.append(C_k)
        gate_weights.append(w_k)

    # 4. Softmax weighting
    # softmax over K sub-spaces
    exp_w = [math.exp(w) for w in gate_weights]
    total_exp = sum(exp_w)
    softmax_w = [e / total_exp for e in exp_w]

    # Final color
    final_color = [sum(softmax_w[k] * colors[k][c] for k in range(K)) for c in range(3)]

    return final_color
```

**Parameters:**
*   $K$: Total sub-space number, with higher values required for scenes with complex reflections and refractions [S1, S2].
*   $d$: Feature dimension of the neural feature field [S1].

**Edge Cases and Pitfalls:**
*   **Complex Scenes:** Highly complex reflective and refractive scenes may require a larger $K$ to model accurately [S2].
*   **Multi-view Consistency:** The method specifically addresses violations of multi-view consistency caused by mirrors; standard NeRF fails here by treating virtual images as textures [S1].

## Operating characteristics
*   **Time and Memory Complexity:** The method introduces small computational overheads for training and inference compared to single-space NeRF methods [S1, S2]. The overhead comes from the additional MLPs (Decoder and Gate) and the integration over $K$ sub-spaces [G].
*   **Measured Performance:** On Mip-NeRF 360, the method improves PSNR by 4.15 dB on reflective regions with 0.5% extra parameters [S1]. On TensoRF, it improves PSNR by 2.71 dB on reflective regions with 0.046% extra parameters [S1]. It does not degrade rendering quality on non-reflective regions [S1].
*   **Strengths:** The method automatically handles mirror-like objects in 360-degree rendering without manual labeling of reflective surfaces [S1]. It significantly outperforms existing single-space NeRF methods in scenes with complex light paths through mirror-like objects [S1].
*   **Limitations:** The method may require more sub-spaces for very complex scenes [S2].
*   **When to Use:** The method should be used when rendering scenes with reflective or refractive objects (e.g., mirrors, glass) where multi-view consistency is violated [G].
*   **When Not to Use:** The method should not be used for simple scenes without significant reflections or refractions, as the overhead may be unnecessary since standard NeRF performs well [G].

## Background
MS-NeRF was proposed by Z.X. Yin et al. and published in IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI) in 2025, with a preliminary version at CVPR [S1]. It addresses the limitation of existing NeRF methods that suffer from blurry or distorted rendering when reflective objects are present [S1]. The authors constructed a novel dataset with 33 synthetic and 7 real captured scenes with complex reflection and refraction to benchmark robustness [S1]. The method is designed as an enhancement module for both MLP-based (NeRF, Mip-NeRF, Mip-NeRF 360) and grid-based (TensoRF, iNGP) NeRF methods, and has been integrated with reconstruction methods like NeuS [S1].

## Sources
[S1] MS-NeRF: Multi-Space Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3540074, fetched 2026-10-26
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
