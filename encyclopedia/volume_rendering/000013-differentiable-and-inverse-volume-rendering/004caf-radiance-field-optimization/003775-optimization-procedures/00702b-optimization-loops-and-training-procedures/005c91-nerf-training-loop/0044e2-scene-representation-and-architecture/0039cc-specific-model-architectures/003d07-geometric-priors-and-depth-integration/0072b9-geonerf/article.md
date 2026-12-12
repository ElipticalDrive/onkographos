# GeoNeRF

Also called: GeoNeRF

## Overview
GeoNeRF is a neural radiance field method that extracts 2D image features from source views using a pretrained Feature Pyramid Network, constructs a cascaded 3D cost volume via plane sweeping, and refines features using a Transformer and AutoEncoder [S1]. It addresses novel view synthesis by combining a geometric morphology reasoner with a renderer [S3]. Unlike per-scene NeRF optimization, it uses a pretrained architecture that generalizes to new scenes and can be fine-tuned to outperform pixelNeRF and MVSNeRF on DTU, NeRF synthetic, and LLF Forward Facing datasets [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A sequence of source views (images with known camera poses).
- **Outputs:** Rendered images for novel viewpoints.

**Data Structures:**
1.  **2D Image Features:** Extracted from each source view using a pretrained Feature Pyramid Network (FPN) [S1].
2.  **Cascaded 3D Cost Volume:** Constructed via plane sweeping from the 2D features [S1].
3.  **Feature Tokens:** For each query point along a ray, one view-independent and multiple view-dependent feature tokens are extracted from the cost volume [S1].

**Algorithm Steps:**
1.  **Feature Extraction:** For each of the $N$ source views, extract 2D image features using a pretrained FPN [S1].
2.  **Cost Volume Construction:** Construct a cascading 3D cost volume using plane sweeping on the extracted 2D features [S1].
3.  **Ray Sampling and Token Extraction:** For a given ray and a set of $N$ query points along it, extract one view-independent and multiple view-dependent feature tokens from the cascaded cost volume [S1].
4.  **Feature Refinement (Transformer):** Refine the extracted tokens using a Transformer-based attention mechanism [S1, S3].
5.  **Density Prediction (AutoEncoder):** Feed the $N$ view-independent tokens into an AutoEncoder, which outputs $N$ density values ($\sigma$) along the ray [S1].
6.  **Color Prediction (MLP):** Feed each of the $N$ sets of view-dependent tokens into a Multi-Layer Perceptron (MLP), which outputs the color ($c$) for each query point [S1].
7.  **Volume Rendering:** Use volume rendering to composite the densities and colors into the final image pixel value [S3].

**Formulas:**
The visibility is computed as a cumulative density function written as a weighted sum of sigmoid functions [S1]. Let $\sigma_i$ be the density at query point $i$ and $\delta_i$ be the distance between query points [S1]. The weight $w_i$ for point $i$ is:
$$ w_i = T_i \sigma_i \delta_i $$
where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance [S1]. The final color $C$ is:
$$ C = \sum_{i=1}^{N} w_i c_i $$

**Parameters:**
- $N$: Number of query points along a ray. Not given in the sources.
- Plane sweeping depth range: Not given in the sources.

**Edge Cases and Pitfalls:**
- Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GeoNeRF_render(source_views, camera_poses, query_points):
    # Step 1: Extract 2D features using pretrained FPN [S1]
    features_2d = [pretrained_FPN(view) for view in source_views]
    
    # Step 2: Construct cascaded 3D cost volume via plane sweeping [S1]
    # Not given in the sources. Standard plane sweeping aggregates multi-view features across depth hypotheses.
    cost_volume = plane_sweeping(features_2d, camera_poses)
    
    # Step 3: Extract tokens for query points [S1]
    view_independent_tokens = []
    view_dependent_tokens = []
    for point in query_points:
        # Not given in the sources. Samples the cost volume to extract one view-independent and multiple view-dependent tokens.
        vi_token = extract_view_independent_token(cost_volume, point)
        vd_tokens = extract_view_dependent_tokens(cost_volume, point)
        view_independent_tokens.append(vi_token)
        view_dependent_tokens.append(vd_tokens)
        
    # Step 4: Refine tokens using Transformer [S1, S3]
    # Not given in the sources. Applies Transformer-based attention to refine features.
    refined_vi_tokens = transformer_refine(view_independent_tokens)
    refined_vd_tokens = transformer_refine(view_dependent_tokens)
    
    # Step 5: Predict densities using AutoEncoder [S1]
    # Not given in the sources. Feeds view-independent tokens through an AutoEncoder to output densities.
    densities = autoencoder_predict_density(refined_vi_tokens)
    
    # Step 6: Predict colors using MLP [S1]
    # Not given in the sources. Feeds view-dependent tokens through an MLP to output colors.
    colors = [mlp_predict_color(vd_token) for vd_token in refined_vd_tokens]
    
    # Step 7: Volume rendering [S3]
    # Standard volume rendering composites densities and colors along rays.
    rendered_image = volume_render(densities, colors, query_points)
    return rendered_image
```

## Operating characteristics
- **Time Complexity:** Depends on the number of query points $N$ and the size of the cost volume. Not given in the sources.
- **Memory Complexity:** Requires storing the 3D cost volume and features for all views. Not given in the sources.
- **Measured Performance:** Outperforms pixelNeRF and MVSNeRF on DTU, NeRF synthetic, and LLF Forward Facing datasets [S1].
- **Strengths:** Generalizes well to new scenes; can be fine-tuned per scene [S1].
- **Limitations:** Relies on pretrained components; computational cost of Transformer and cost volume construction. Not given in the sources.
- **When to use:** When generalization to new scenes is required and multi-view inputs are available. Not given in the sources.
- **When not to use:** When single-view synthesis is required or when computational resources are extremely limited. Not given in the sources.

## Background
GeoNeRF was proposed in November 2021 [S1]. Source [S3] dates the proposal to 2022. It uses a pretrained architecture that generalizes to new scenes [S1]. The method combines geometric reasoning (via cost volumes and Transformers) with appearance rendering (via AutoEncoders and MLPs) [S3]. It was shown to outperform existing methods on several benchmark datasets [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
