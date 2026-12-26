# MS-NeRF

Also called: MS-Mip-NeRF, MS-NeRF MLP-based Module, Multi-Space Neural Radiation Field

## Overview
MS-NeRF (Multi-Space Neural Radiance Field) is a method for novel view synthesis that extends standard MLP-based NeRF architectures to accurately model unbounded virtual scenes containing reflective and refractive surfaces, such as mirrors [S1, S2]. It solves the problem of rendering distortion and blurring caused by reflection or refraction, where standard NeRF fails to maintain multi-view consistency [S2]. Unlike sibling methods like Ref-NeRF, which require manually labeled masks for reflective surfaces and fail on 360-degree scenes, MS-NeRF automatically handles these effects without extra supervision [S1]. It achieves this by decomposing the radiance field into $K$ parallel sub-spaces, each representing a characteristic field, and integrating their outputs via a learned gating mechanism and summation [S2].

## How it works
MS-NeRF modifies the standard NeRF output and volumetric rendering pipeline to produce multiple sets of density and features rather than a single density and color vector [S2]. These features are decoded into RGB images in parallel sub-spaces and integrated by summation to produce the final pixel color [S2].

**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, direction $\mathbf{d}$, near/far bounds, and sampling points $\mathbf{x}_i$ along the ray.
*   **Output:** Final pixel color $C(\mathbf{r})$.

**Data Structures:**
The method introduces three hyperparameters [S1]:
1.  $K$: The number of sub-spaces. Typical values are 2, 4, 6, 8, or 16, depending on scene complexity [S1].
2.  $d$: The dimension of the output feature vector from the base network. Typical values are 24, 48, 64, or 128. $d=24$ encodes sufficient information, while $d=48$ offers more stable performance [S1].
3.  $h$: The hidden layer dimension of the Decoder MLP and Gate MLP. Typical values are 24, 48, 64, or 128 [S1].

**Network Components:**
1.  **Base Network ($F_{base}$):** An MLP (typically the density network from the baseline NeRF/Mip-NeRF) that takes encoded position $\gamma(\mathbf{x})$ and outputs a feature vector $\mathbf{f} \in \mathbb{R}^d$ and density $\sigma$ [G]. In MS-NeRF, this outputs $K$ sets of features $\{\mathbf{f}_k\}_{k=1}^K$ and densities $\{\sigma_k\}_{k=1}^K$ [S2].
2.  **Decoder MLPs ($D_k$):** For each subspace $k \in \{1, \dots, K\}$, a Decoder MLP takes the feature vector $\mathbf{f}_k$ and the viewing direction $\mathbf{d}$ to predict an RGB color $\mathbf{c}_k$ [S2].
3.  **Gate MLP ($G$):** A single MLP takes the feature vector $\mathbf{f}_k$ (or concatenated features) to predict a pixel-level weight $w_k$ for each subspace [S2].

**Numbered Steps:**
1.  **Sampling:** Sample $N$ points $\mathbf{x}_i$ along the ray $\mathbf{r}$ [G].
2.  **Feature Extraction:** For each point $\mathbf{x}_i$, pass the encoded position $\gamma(\mathbf{x}_i)$ through the modified base network to obtain $K$ feature vectors $\mathbf{f}_{i,k}$ and densities $\sigma_{i,k}$ for $k=1 \dots K$ [S2].
3.  **Volumetric Rendering of Features:** Perform volumetric rendering for each subspace $k$ independently to generate a feature map (or color map) $C_k(\mathbf{r})$ [S2].
    $$
    C_k(\mathbf{r}) = \sum_{i=1}^N T_{i,k} \alpha_{i,k} \mathbf{c}_{i,k}
    $$
    where $\alpha_{i,k} = 1 - \exp(-\sigma_{i,k} \delta_i)$, $T_{i,k} = \prod_{j=1}^{i-1} (1 - \alpha_{j,k})$, and $\mathbf{c}_{i,k} = D_k(\mathbf{f}_{i,k}, \mathbf{d})$ [G].
4.  **Gating:** For each subspace $k$, compute a weight $w_k$ using the Gate MLP [S2]. The source states "Gate MLP obtains pixel-level weights for the feature maps" [S2].
5.  **Integration:** Combine the rendered color maps from all sub-spaces by summation to obtain the final result [S2].
    $$
    C(\mathbf{r}) = \sum_{k=1}^K w_k C_k(\mathbf{r})
    $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ms_nerf_render(ray_origins, ray_directions, near, far, num_samples, K, d, h, base_net, decoders, gate_net):
    # 1. Sample points along the ray
    t = linspace(0.0, 1.0, num_samples)
    z = near * (1.0 - t) + far * t
    pts = ray_origins[:, None, :] + ray_directions[:, None, :] * z[:, :, None]
    
    # 2. Feature extraction
    # base_net outputs density and features for all K subspaces
    sigma, feats = base_net(pts) 
    # sigma: (B, N), feats: (B, N, K*d)
    feats = reshape(feats, (B, N, K, d))
    sigma = expand_dims(sigma, axis=2) # (B, N, 1)
    
    rendered = []
    for k in range(K):
        f_k = feats[:, :, k, :]
        s_k = sigma[:, :, 0]
        
        # 3. Volumetric rendering
        delta = z[:, 1:] - z[:, :-1]
        delta = concat([delta, [1e10]], axis=1)
        alpha = 1.0 - exp(-relu(s_k) * delta)
        T = cumprod(concat([ones_like(alpha[:, :1]), 1.0 - alpha], axis=1), axis=1)[:, :-1]
        
        d_exp = expand_dims(ray_directions, axis=1)
        c_k = decoders[k](concat([f_k, d_exp], axis=-1))
        
        w = T * alpha[:, :, None]
        C_k = sum(w * c_k, axis=1)
        rendered.append(C_k)
        
    # 4 & 5. Gating and Integration
    f_mean = mean(feats, axis=(1, 2))
    logits = gate_net(f_mean)
    weights = softmax(logits, axis=1)
    
    rendered_stack = stack(rendered, axis=1)
    final_color = sum(rendered_stack * weights[:, :, None], axis=1)
    return final_color
```

**Edge Cases and Pitfalls:**
*   **Precision:** The summation of $K$ rendered images requires careful handling of numerical stability, especially if weights are very small [G].
*   **Boundaries:** The method assumes the scene is unbounded. Sampling near $far$ should be handled with care to avoid artifacts from infinite density [G].
*   **Degenerate Input:** If $K=1$, the method reduces to standard NeRF (with a redundant gate) [G]. If $d$ is too small, the feature space may not capture the complexity of reflective surfaces [G].

## Operating characteristics
*   **Time Complexity:** The method increases computational cost by a factor of $K$ for the rendering pass (since $K$ sub-spaces are rendered) plus the cost of the Gate MLP. The base network is modified to output $K$ features, increasing forward pass cost slightly [G].
*   **Memory Complexity:** Memory usage increases by a factor of $K$ for storing intermediate features during rendering [G].
*   **Measured Performance:** On the Mip-NeRF 360 baseline, MS-Mip-NeRF 360 achieves a 4.15 dB PSNR improvement with only 0.5% extra parameters (9.052M vs 9.007M) [S1]. On synthetic, real, and RFFR datasets, the PSNR index is 2-4 points higher than baselines [S2].
*   **Strengths:** Automatically handles reflective/refractive surfaces without manual masks; works on 360-degree scenes; minimal parameter overhead [S1, S2].
*   **Limitations:** Requires tuning of hyperparameters $K, d, h$; increased rendering time proportional to $K$ [G].
*   **When to use:** Scenes with mirrors, glass, or other reflective/refractive elements where standard NeRF fails [S1, S2].
*   **When not to use:** Simple scenes without reflections (standard NeRF is sufficient); real-time applications where $K$ rendering passes are too slow [G].

## Background
MS-NeRF was introduced to address the limitations of standard NeRF in handling reflective and refractive surfaces, which cause multi-view inconsistency and rendering artifacts [S2]. It extends MLP-based NeRF methods (NeRF, Mip-NeRF, Mip-NeRF 360) by decomposing the radiance field into multiple sub-spaces [S1]. The method was developed to handle unbounded virtual scenes and was shown to outperform Ref-NeRF, which requires manual masks and fails on 360-degree scenes [S1]. The work is published in IEEE Transactions on Pattern Analysis and Machine Intelligence in 2025 [S1].

## Sources
[S1] MS-NeRF: Multi-Space Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3540074, fetched 2026-10-26
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
