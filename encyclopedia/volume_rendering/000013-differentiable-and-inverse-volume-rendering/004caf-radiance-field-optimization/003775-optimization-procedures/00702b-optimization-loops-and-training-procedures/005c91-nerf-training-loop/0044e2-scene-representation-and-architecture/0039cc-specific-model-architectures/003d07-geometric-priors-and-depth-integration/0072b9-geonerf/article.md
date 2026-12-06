# GeoNeRF

Also called: GeoNeRF, A model with two parts: a geometric morphology reasoner and a renderer. The reasoner builds a cascaded cost volume for source view sequences. The renderer infers geometric and appearance representations using a Transformer-based attention mechanism and cascaded cost volumes, then renders fine images

## Overview
GeoNeRF is a generalizable novel view synthesis method that extracts 2D image features from every view using a pretrained Feature Pyramid Network (FPN), constructs a cascading 3D cost volume via plane sweeping, and refines features using a Transformer and AutoEncoder [S1]. It sets itself apart from sibling methods like pixelNeRF and MVSNeRF by explicitly separating geometric morphology reasoning from appearance rendering through a cascaded cost volume and Transformer-based attention, allowing it to generalize well to new scenes without per-scene optimization [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of $N$ source views (images and their calibrated camera poses).
*   **Outputs:** Rendered fine images for novel viewpoints.

**Data Structures:**
1.  **Cascaded 3D Cost Volume:** Constructed via plane sweeping from the 2D features extracted by the FPN. The specific bit-packing or memory layout is not given in the sources [S1].
2.  **Feature Tokens:** For each of the $N$ query points along a ray, the system maintains:
    *   One view-independent token.
    *   Multiple view-dependent tokens.
    *   The size of these tokens is not specified [S1].

**Steps:**
1.  **Feature Extraction:** Extract 2D image features from every source view using a pretrained Feature Pyramid Network (FPN) [S1].
2.  **Cost Volume Construction:** Construct a cascading 3D cost volume using plane sweeping on the extracted features [S1].
3.  **Token Extraction:** For each of the $N$ query points along a ray, extract one view-independent and multiple view-dependent feature tokens from the cost volume and image features [S1].
4.  **Transformer Refinement:** Refine the extracted tokens using a Transformer-based attention mechanism [S1].
5.  **Geometry Inference:** Refine the $N$ view-independent tokens through an AutoEncoder. The AutoEncoder outputs the $N$ densities along the ray [S1].
6.  **Appearance Inference:** Feed the $N$ sets of view-dependent tokens into separate Multi-Layer Perceptrons (MLPs). Each MLP extracts the color for its corresponding query point [S1].
7.  **Volume Rendering:** Use standard volume rendering technology to render fine images from the computed densities and colors [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GeoNeRF(source_views):
    """
    source_views: List of (image, camera_pose) tuples.
    Returns: Rendered image for a target viewpoint.
    """
    # Step 1: Feature Extraction
    # Extract 2D features using a pretrained FPN
    features = []
    for image, _ in source_views:
        feat = FeaturePyramidNetwork(image)
        features.append(feat)

    # Step 2: Cost Volume Construction
    # Construct cascading 3D cost volume via plane sweeping
    # Note: Specific plane sweeping parameters (depth range, intervals) are not given
    cost_volume = PlaneSweeping(features)

    # Step 3: Token Extraction for Query Points
    # Define N query points along the ray for the target viewpoint
    query_points = GetRayQueryPoints(target_camera_pose, N)
    
    view_independent_tokens = []
    view_dependent_tokens_list = []
    
    for point in query_points:
        # Extract tokens from cost volume and features
        vi_token, vd_tokens = ExtractTokens(point, cost_volume, features)
        view_independent_tokens.append(vi_token)
        view_dependent_tokens_list.append(vd_tokens)

    # Step 4: Transformer Refinement
    # Refine tokens using Transformer attention
    # Note: Specific attention heads or layers are not given
    refined_vi_tokens = TransformerRefine(view_independent_tokens)
    refined_vd_tokens_list = [TransformerRefine(vd_tokens) for vd_tokens in view_dependent_tokens_list]

    # Step 5: Geometry Inference (AutoEncoder)
    # AutoEncoder returns N densities along the ray
    densities = AutoEncoder(refined_vi_tokens)

    # Step 6: Appearance Inference (MLPs)
    # Each set of view-dependent tokens goes into an MLP to extract color
    colors = []
    for refined_vd_tokens in refined_vd_tokens_list:
        color = MLP(refined_vd_tokens)
        colors.append(color)

    # Step 7: Volume Rendering
    # Render fine images using densities and colors
    rendered_image = VolumeRendering(densities, colors, query_points)
    
    return rendered_image
```

**Parameters and Edge Cases:**
*   **Pretraining:** The components (FPN, Transformer, AutoEncoder, MLPs) can be pretrained and generalized to new scenes [S1].
*   **Fine-tuning:** The model can be fine-tuned per scene to achieve better results [S1].
*   **Edge Cases:** The architecture allows for complex occlusion reasoning [S3]. Precision issues related to the plane sweeping depth range are not specified [S1].

## Operating characteristics
*   **Performance:** Outperforms pixelNeRF and MVSNeRF on DTU, NeRF synthetic, and LLF Forward Facing datasets [S1].
*   **Generalization:** Generalizes well to new scenes without per-scene optimization, though fine-tuning improves results [S1].
*   **Complexity:** Not given in the sources.
*   **Strengths:** Handles complex occlusions; allows for generalizable synthesis [S1, S3].
*   **Limitations:** Not given in the sources.

## Background
GeoNeRF was proposed by Johari et al. in November 2021 [S3]. It is cited in the context of concurrent methods like LOLNeRF (November 2021) and RegNeRF (December 2021) [S1]. It is evaluated on the DTU dataset (80 scenes, 49 or 64 calibrated cameras, 1200x1600 resolution images), NeRF synthetic dataset, and LLF Forward Facing dataset [S1, S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
