# INPC Inference & Rendering Pipeline

Also called: INPC Pipeline

## Overview
The INPC (Implicit Neural Point Cloud) Inference & Rendering Pipeline is a splatting-based method that renders high-quality radiance fields by blending multisampled splats into feature images, applying global sorting, and refining the output via a U-Net and tone mapping module [S1]. It distinguishes itself from explicit point-based siblings like 3D Gaussian Splatting [3DGS](3DGS.md) or TRIPS [TRIPS](TRIPS.md) by using an implicit point cloud formulation with a view-independent sampling algorithm, which allows for superior image quality at the cost of higher computational overhead during the sorting and post-processing stages [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained implicit neural point cloud model (defined by an octree structure and neural networks for attributes), camera parameters (view matrix, projection matrix, resolution), and a configuration setting (e.g., 8M or 33M samples) [S1].
*   **Output:** A final rendered image (color and/or feature map) [S1].

**Data Structures:**
The method relies on an octree-based data structure to manage the point cloud [S1]. The specific field layouts of the octree nodes and the neural network weights are not detailed in the sources [S1]. The pipeline processes points defined by position $\mathbf{p}$ and associated implicit attributes [S1].

**Steps:**
1.  **Sampling:** Generate a set of points for the current viewpoint using a view-independent sampling algorithm [S1]. For the default configuration, this involves 33 million samples per training iteration; for the fast configuration, 8 million samples [S1]. During inference, 4× multisampling is applied, meaning each point is sampled 4 times to reduce aliasing [S1].
2.  **Splatting:** Transform the sampled points into screen space and rasterize them as splats [S1]. The splats are blended into feature images [S1]. The number of blended splats depends on the configuration: up to 528 million splats (4×33M points) for the default configuration, or 128 million splats (4×8M points) for the fast configuration [S1].
3.  **Global Sorting:** Perform a global sort of the splats [S1]. This step is identified as the primary rendering bottleneck [S1].
4.  **Post-Processing:** Apply a U-Net architecture followed by a tone mapping module to the rendered feature images [S1]. This step corrects artifacts and enhances high-frequency details [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_inpc(model, camera, config):
    # 1. Sampling: Generate points using a view-independent sampling algorithm
    # config.num_samples is 8M or 33M; 4x multisampling is applied during inference
    points = model.sample_view_independent(num_samples=config.num_samples, multisample=4)
    
    # 2. Splatting: Transform points to screen space and rasterize into feature images
    # Blends up to 528M splats (4x33M) or 128M splats (4x8M) per feature image
    feature_images = []
    for point in points:
        screen_pos = camera.project(point.position)
        contribution = point.compute_splat_contribution(screen_pos)
        feature_images.append(contribution)
    rendered_features = accumulate_splats(feature_images)
    
    # 3. Global Sorting: Sort all splats globally (identified as the rendering bottleneck)
    # The sources do not provide the specific sorting algorithm details.
    sorted_features = sort_splats_globally(rendered_features)
    
    # 4. Post-Processing: Apply U-Net architecture followed by tone mapping
    # The sources do not provide the exact U-Net architecture or tone mapping formula.
    refined_features = apply_unet(sorted_features)
    final_image = apply_tone_mapping(refined_features)
    
    return final_image

def accumulate_splats(splats):
    # Standard accumulation of splat contributions into feature images
    return [[sum(s[i] for s in splats) for i in range(len(splats[0]))] for splats in zip(*splats)]

def sort_splats_globally(features):
    # Global sort of splats; algorithm details not provided in sources
    return sorted(features, key=lambda f: f.depth)

def apply_unet(features):
    # U-Net architecture pass; exact architecture not provided in sources
    return features

def apply_tone_mapping(features):
    # Tone mapping pass; exact formula not provided in sources
    return features
```

**Parameters:**
*   `num_samples`: The number of samples per training iteration. Default is 33M; Fast configuration is 8M [S1].
*   `multisample`: Set to 4 for inference to blend multiple splats per point [S1].
*   `resolution`: Standard resolutions tested include 2000×1085 pixels [S1].

**Edge Cases and Pitfalls:**
*   **Sorting Bottleneck:** Global sorting significantly impacts real-time performance, making it slower than explicit point-based methods [S1].
*   **Pixel Budget Limits:** Pre-extracting a global point cloud (e.g., 67M points) may be insufficient for high-resolution scenes like Tanks and Temples due to pixel budget limits [S1].
*   **Thin Structures:** The sampling algorithm may miss thin structures if multisampling is disabled [S1].
*   **Temporal Stability:** Minor temporal instability may occur during inference, a common issue with CNN-based post-processing [S1].
*   **Fine Detail Near Camera:** The method may struggle to reconstruct fine geometric details close to the camera, similar to 3DGS and Zip-NeRF [S1].

## Subtopics

### Implicit Neural Point Clouds
The underlying representation uses an octree-based data structure and a view-independent sampling algorithm to manage the point cloud [S1]. [Link to Implicit Neural Point Clouds](implicit-neural-point-clouds.md)

### U-Net Post-Processing
A convolutional neural network (U-Net) is used to refine rasterized features and address artifacts, followed by a tone mapping module [S1]. [Link to U-Net Rendering](unet-rendering.md)

## Operating characteristics
*   **Time Complexity:** The global sorting step is the bottleneck, leading to higher latency compared to explicit point-based methods [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** On an RTX 4090 GPU at 2000×1085 resolution with the 8M configuration:
    *   Sampling: 51ms
    *   Rendering: 16ms
    *   Total: 37ms (~9 fps) [S1].
    *   With pre-extracted global point cloud: Total 26ms [S1].
*   **Scaling:** The method scales with the number of samples (8M vs 33M), with the 33M configuration blending up to 528 million splats [S1].
*   **Strengths:** High image quality, outperforming Zip-NeRF and comparable to explicit methods in perceived quality [S1].
*   **Limitations:** Slower than 3DGS, TRIPS, and ADOP due to sorting and post-processing overhead [S1].

## Background
The INPC method was introduced in the paper "INPC: Implicit Neural Point Clouds for Radiance Field Rendering" [S1]. It builds upon the splatting family of volume rendering techniques, leveraging implicit neural representations to enhance the quality of point-based rendering [G]. The method was evaluated on benchmarks such as Mip-NeRF360 and Tanks and Temples [S1].

## Sources
[S1] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
