# Octree-GS


## Overview
Octree-GS is a level-of-detail (LOD) structured 3D Gaussian splatting method designed to enable consistent real-time rendering in large, complex scenes by decomposing scene representation into hierarchical LOD levels [S1]. Unlike conventional 3D-GS methods that treat all Gaussians equally, Octree-GS assigns anchor Gaussians to specific octree levels, allowing the renderer to adaptively fetch higher-detail anchors based on the camera's distance to occupied voxels, thereby addressing aliasing issues and rendering bottlenecks inherent in standard 3D-GS and Scaffold-GS [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse point cloud representing the scene geometry [S1].
*   **Output:** A rendered image from a novel view, utilizing a hierarchical set of 3D Gaussians organized in an octree structure [S1].

**Data Structures:**
1.  **Octree:** A spatial data structure constructed over the bounded 3D space of the scene, where each node represents a voxel [S1].
2.  **Anchor Gaussians:** A set of 3D Gaussians assigned to specific octree levels, where each anchor Gaussian is associated with a specific LOD level $\ell$ [S1].
3.  **LOD Bias:** A learnable scalar parameter $b_i$ for each anchor Gaussian $i$, acting as a residual to the LOD level [S1].

**Algorithm Steps:**

1.  **Octree Construction:**
    Starting from the input sparse point cloud, construct an octree for the bounded 3D space [S1].

2.  **Anchor Gaussian Assignment:**
    Assign a set of anchor Gaussians to each octree level, where each level $\ell$ provides anchor Gaussians assigned to the corresponding LOD level [S1]. The training process is progressive, guiding coarse-to-fine reconstruction to avoid overlapping between different LOD levels [S1].

3.  **LOD Level Determination:**
    For each occupied anchor voxel in the octree, determine the required LOD level $\ell$ based on the distance from the observation center (camera) [S1].

4.  **Gaussian Invocation:**
    Invoke all anchor Gaussians up to the determined level $\ell$ for final rendering in an accumulation manner, gradually fetching anchors from higher LODs as needed [S1].

5.  **Rendering:**
    Render the scene using the invoked set of Gaussians, where the LOD bias parameter supplements high-frequency regions with more consistent details during inference [S1].

**Formulas and Parameters:**
*   **LOD Level Selection:** The level $\ell$ for a voxel is determined by the distance $d$ from the camera [S1]. The specific function mapping $d \to \ell$ is not explicitly defined in the sources [S1].
*   **LOD Bias:** A learnable parameter $b_i$ for each anchor Gaussian $i$ [S1]. It acts as a residual to the LOD level, effectively shifting the effective LOD of the Gaussian to better capture high-frequency details like sharp edges [S1].
*   **Training Loss:** Standard image reconstruction loss plus additional regularization loss following the practice of Scaffold-GS [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_octree_gs(camera_pos, voxels, anchor_gaussians, lod_biases, width=1024, height=1024):
    """
    Renders a scene using Octree-GS.
    Args:
        camera_pos: tuple (x, y, z) of camera coordinates.
        voxels: list of voxel objects, each with .center (x, y, z), .lod_level, and .max_lod.
        anchor_gaussians: list of Gaussian objects, each with .id, .lod_level, and standard 3D-GS properties.
        lod_biases: list of floats, one per anchor Gaussian.
        width, height: image dimensions.
    Returns:
        Rendered image.
    """
    active_gaussians = []
    for voxel in voxels:
        dx = voxel.center[0] - camera_pos[0]
        dy = voxel.center[1] - camera_pos[1]
        dz = voxel.center[2] - camera_pos[2]
        distance = math.sqrt(dx*dx + dy*dy + dz*dz)
        # Determine LOD level from distance [G]
        required_lod = max(0, min(voxel.max_lod, int(distance / voxel.step_size)))
        for g in anchor_gaussians:
            if g.lod_level <= required_lod:
                # LOD bias acts as a residual to the LOD level [S1]
                effective_lod = g.lod_level + lod_biases[g.id]
                if effective_lod <= required_lod:
                    active_gaussians.append(g)
    # Standard 3D Gaussian Splatting rasterization accumulates active Gaussians to the image [G]
    return rasterize(active_gaussians, width, height)

def rasterize(gaussians, width, height):
    # Standard 3D Gaussian Splatting projection and accumulation [G]
    image = [[0.0 for _ in range(width)] for _ in range(height)]
    return image
```

**Edge Cases and Pitfalls:**
*   **Aliasing:** Octree-GS effectively addresses aliasing issues inherent to 3D-GS and Scaffold-GS by adaptively handling changed footprint sizes [S1].
*   **Overlapping:** Progressive training is used to avoid overlapping between different LOD levels, which reduces the number of rendered Gaussians and improves rendering accuracy of coarser LOD levels [S1].
*   **High-Frequency Details:** LOD bias is crucial for supplementing high-frequency regions (e.g., sharp edges) with consistent details [S1].

## Operating characteristics
*   **Performance:** Octree-GS guarantees continuous real-time rendering in large scenes [S1]. It shows significant advantages over SOTA methods when rendering high-altitude views [S1].
*   **Visual Quality:** It successfully captures very fine details, particularly for objects with thin structures such as trees, light-bulbs, and decorative texts [S1].
*   **Scalability:** By using an octree structure and LOD decomposition, it manages the excessive number of Gaussians that cause rendering bottlenecks in standard 3D-GS for large scenes [S1].
*   **Limitations:** The specific computational complexity (time/memory) is not quantified in the sources [S1]. The method relies on the effectiveness of the LOD level determination function, which is not explicitly defined [S1].

## Background
*   **Origin:** Introduced by Kerui Ren, Lihan Jiang, Tao Lu, Mulin Yu, Linning Xu, Zhangkai Ni, and Bo Dai from Shanghai Artificial Intelligence Laboratory, Tongji University, University of Science and Technology of China, and The Chinese University of Hong Kong [S1].
*   **Context:** Developed to address the rendering bottlenecks of 3D Gaussian splatting (3D-GS) in large scenes with complex details, where the excessive number of Gaussians leads to performance issues [S1]. It builds on [CityGaussian / VastGaussian / DoGaussian](6143-citygaussian-vastgaussian-dogaussian.md) but introduces a specific LOD-structured approach with anchor Gaussians and LOD bias [S1].

## Sources
[S1] Octree-GS: Towards Consistent Real-time Rendering with ..., https://city-super.github.io/octree-gs/, fetched 2026-10-28
