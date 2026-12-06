# MS-NeRF

Also called: MS-Mip-NeRF, MS-NeRF MLP-based Module, Multi-Space Neural Radiation Field

## Overview
MS-NeRF (Multi-Space Neural Radiance Field) is a scene representation method that extends MLP-based NeRF architectures to handle unbounded virtual scenes containing reflective and refractive surfaces, such as mirrors [S1, S2]. Standard NeRF methods fail to maintain multi-view consistency in the presence of such surfaces, leading to rendering distortion and blurring [S2]. MS-NeRF addresses this by decomposing the radiance field into $K$ parallel sub-spaces, each representing a characteristic field, allowing the model to automatically handle mirror objects in 360-degree scenes without requiring manually labeled masks [S1, S2]. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [G].

## How it works
MS-NeRF modifies the standard NeRF output and volumetric rendering pipeline to support multiple sub-spaces [S2]. The method replaces the direct output of density and color with density and intermediate features, which are then decoded and weighted per sub-space [S2].

### Inputs and Outputs
*   **Inputs:** Camera parameters (position, orientation, intrinsics), sampling points along rays, and hyperparameters $K$ (number of sub-spaces), $d$ (feature dimension), and $h$ (hidden layer dimension) [S1, S2].
*   **Outputs:** Final RGB color for each pixel [S2].

### Data Structures
The core data structure is the set of $K$ parallel sub-spaces [S1, S2]. Each sub-space $k \in \{1, \dots, K\}$ maintains its own density and feature representation [S2].

1.  **Sub-space Fields:** For each sub-space $k$, the network outputs a density $\sigma_k$ and a feature vector $\mathbf{f}_k \in \mathbb{R}^d$ [S2].
2.  **Decoder MLP:** A multi-layer perceptron specific to sub-space $k$ that maps $\mathbf{f}_k$ to an RGB color $\hat{\mathbf{c}}_k$ [S2].
3.  **Gate MLP:** A multi-layer perceptron that outputs pixel-level weights for combining the sub-spaces [S2].

### Parameters
*   $K$: Number of sub-spaces. Typical values: 2, 4, 6, 8, 16 [S1].
*   $d$: Dimension of the output feature vector. Typical values: 24, 48, 64, 128. $d=24$ encodes sufficient information; $d=48$ provides better stable performance [S1].
*   $h$: Hidden layer dimension of the Decoder MLP and Gate MLP. Typical values: 24, 48, 64, 128 [S1].

### Algorithm Steps
1.  **Initialization:** Select hyperparameters $K, d, h$ based on scene complexity [S1]. Integrate the MS module into a baseline NeRF architecture (e.g., NeRF, Mip-NeRF, Mip-NeRF 360) [S1].
2.  **Multi-Space Sampling:** For a given ray, sample points along the ray [G]. For each point, query the modified NeRF network to obtain $K$ sets of density and feature values: $\{(\sigma_{k}, \mathbf{f}_{k})\}_{k=1}^{K}$ [S2].
3.  **Volumetric Rendering of Features:** Perform volumetric rendering for each sub-space $k$ independently to generate a feature map [S2]. This involves accumulating the density $\sigma_k$ and the feature vector $\mathbf{f}_k$ along the ray using standard volume rendering integration [S2]. Let the rendered feature for sub-space $k$ be $\mathbf{F}_k$ [S2].
4.  **Decoding:** Apply the Decoder MLP for each sub-space $k$ to decode the rendered feature $\mathbf{F}_k$ into an RGB color $\hat{\mathbf{c}}_k$ [S2].
5.  **Gating:** Apply the Gate MLP to compute pixel-level weights $w_k$ for each sub-space $k$ [S2].
6.  **Integration:** Combine the decoded colors from all sub-spaces using the computed weights via summation to produce the final pixel color $\mathbf{C}$ [S2]:
    $$ \mathbf{C} = \sum_{k=1}^{K} w_k \hat{\mathbf{c}}_k $$
    [S2]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ms_nerf_render(ray_origin, ray_direction, K, d, h, decoder_mlps, gate_mlp, baseline_nerf):
    """
    Renders a single ray using the MS-NeRF method.
    
    Args:
        ray_origin: 3D vector, origin of the ray.
        ray_direction: 3D vector, direction of the ray.
        K: int, number of sub-spaces.
        d: int, feature dimension.
        h: int, hidden dimension for MLPs.
        decoder_mlps: list of K Decoder MLPs.
        gate_mlp: Gate MLP.
        baseline_nerf: The underlying NeRF network (e.g., Mip-NeRF 360).
        
    Returns:
        final_color: 3D vector, the final RGB color.
    """
    # Step 1: Sample points along the ray using the baseline NeRF's sampling strategy
    points = baseline_nerf.sample_points(ray_origin, ray_direction)
    N = len(points)

    # Step 2: Query the baseline NeRF to get density and features for each sub-space
    sigma_list = []
    feature_list = []
    for k in range(K):
        sigma_k, feature_k = baseline_nerf.forward(points, sub_space_index=k)
        sigma_list.append(sigma_k)
        feature_list.append(feature_k)

    # Step 3: Volumetric rendering for each sub-space to get rendered features
    rendered_features = []
    for k in range(K):
        sigma_k = sigma_list[k]
        feature_k = feature_list[k]

        # Compute distances between adjacent points
        deltas = [points[i+1] - points[i] for i in range(N-1)]
        deltas.append([1e10, 1e10, 1e10])
        dists = [math.sqrt(sum(d**2 for d in delta)) for delta in deltas]

        # Compute alpha and transmittance
        alpha = [1.0 - math.exp(-sigma_k[i] * dists[i]) for i in range(N)]
        transmittance = [1.0]
        for i in range(1, N):
            transmittance.append(transmittance[i-1] * (1.0 - alpha[i-1]))

        # Render feature map F_k
        weights = [alpha[i] * transmittance[i] for i in range(N)]
        F_k = [sum(weights[i] * feature_k[i][j] for i in range(N)) for j in range(d)]
        rendered_features.append(F_k)

    # Step 4: Decode features to RGB for each sub-space
    decoded_colors = []
    for k in range(K):
        c_k = decoder_mlps[k](rendered_features[k])
        decoded_colors.append(c_k)

    # Step 5: Compute weights using Gate MLP
    raw_weights = gate_mlp(rendered_features)
    exp_weights = [math.exp(w) for w in raw_weights]
    weights = [e / sum(exp_weights) for e in exp_weights]

    # Step 6: Integrate features by summation
    final_color = [sum(weights[k] * decoded_colors[k][c] for k in range(K)) for c in range(3)]
    return final_color
```

### Edge Cases and Pitfalls
*   **Mirror Masks:** Unlike Ref-NeRF, MS-NeRF does not require manually labeled masks for reflective surfaces, which is a significant advantage for 360-degree scenes where mask annotation is difficult [S1].
*   **Non-Mirror Regions:** The method is designed to not degrade performance on non-mirror regions, maintaining the quality of the baseline NeRF [S1].
*   **Hyperparameter Sensitivity:** The choice of $K, d, h$ affects performance and parameter count. $K$ should be chosen based on scene complexity [S1].

## Operating characteristics
*   **Performance:** On the Mip-NeRF 360 baseline, MS-Mip-NeRF 360 achieves a 4.15 dB PSNR improvement with only 0.5% extra parameters (9.052M vs 9.007M params) [S1].
*   **Metrics:** On Mip-NeRF 360 baseline, MS-Mip-NeRF 360 achieves PSNR 38.84, SSIM 0.977, LPIPS 0.054 [S1].
*   **General Improvement:** On synthetic, real, and RFFR datasets, the PSNR index is 2-4 points higher compared to baselines [S2].
*   **Comparison with Ref-NeRF:** MS-NeRF outperforms Ref-NeRF on mirror regions and handles 360-degree scenes, whereas Ref-NeRF requires accurate masks and fails on 360-degree scenes [S1].
*   **Comparison with NeRFReN:** MS-NeRF does not require accurately labeled masks and succeeds in 360-degree high-fidelity rendering, while NeRFReN fails in such scenarios [S1].
*   **Scalability:** The module is simple and can be scaled by adjusting $K, d, h$ [S1]. It is compatible with both MLP-based (NeRF, Mip-NeRF, Mip-NeRF 360) and grid-based (TensoRF, iNGP) methods [S1].

## Background
MS-NeRF was introduced to address the limitations of standard NeRF in handling reflective and refractive surfaces, which cause rendering distortion and blurring due to the lack of multi-view consistency [S2]. The method was proposed as a multi-space neural radiance field module that decomposes the scene into parallel sub-spaces [S1, S2]. It is based on the work described in "MS-NeRF: Multi-Space Neural Radiance Fields" [S1] and discussed in "Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field" [S2]. The method builds on earlier NeRF variants like Mip-NeRF and Mip-NeRF 360 [S1].

## Sources
[S1] MS-NeRF: Multi-Space Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3540074, fetched 2026-10-26
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
