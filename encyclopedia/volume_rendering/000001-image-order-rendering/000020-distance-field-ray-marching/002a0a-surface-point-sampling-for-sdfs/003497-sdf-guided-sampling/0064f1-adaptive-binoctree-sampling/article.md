# Adaptive Binoctree Sampling

Also called: Adaptive fine voxel sampling, Sphere + coarse + fine voxel sampling

## Overview
Adaptive Binoctree Sampling is a ray sampling strategy for optimizing neural implicit Signed Distance Functions (SDFs) from omnidirectional video [S1]. It solves the problem of inefficient surface localization in large unbounded scenes by replacing standard importance sampling with a hierarchical guide derived from a pre-built spherical binoctree [S1]. Unlike [SDF-guided Sampling](7324-sdf-guided-sampling.md) which may rely on generic distance estimates, this method uses coarse and fine sphoxels to conservatively bound the search space, offering superior accuracy over direct depth supervision methods like [NeuS-facto-D](7324-sdf-guided-sampling.md#sources) [S1].

## How it works
**Inputs:**
*   Input depth maps from omnidirectional video [S1].
*   Camera poses and intrinsics [G].
*   Neural SDF network [G].

**Outputs:**
*   Set of sample points along a ray for SDF evaluation [G].

**Data Structures:**
*   **Spherical Binoctree:** A hierarchical structure representing spherical space, pre-built from input depth maps to establish coarse spatial bounds [S1]. Nodes are classified as "coarse" or "fine" based on subdivision criteria [S1].
*   **Sphoxels:** The leaf nodes or active regions of the binoctree, representing volumetric elements in spherical coordinates [S1].

**Steps:**
1.  **Pre-build Binoctree:** Construct a spherical binoctree from the input depth maps to establish coarse spatial bounds for the scene [S1].
2.  **Subdivision:** Subdivide the spherical space based on solid angle measurement and distance from the camera, creating a spatially variant tree depth that densifies samples near the surface [S1]. (The exact thresholds are not specified in the sources [G].)
3.  **Baseline Sampling:** Initialize ray sampling using sphere sampling as a baseline [S1].
4.  **Coarse Guidance:** Sample points between coarse sphoxels rather than relying solely on sphere bounds to guide the ray into the relevant geometric region [S1].
5.  **Fine Sampling:** Sample fine sphoxels to locate the surface precisely, replacing the standard importance sampling step [S1].

**Parameters:**
*   Total samples per ray: 128 (kept constant for fairness in ablation studies) [S1].
*   Importance sampling baseline: 64 samples per step (distributed over 4 steps) [S1].

**Pitfalls:**
*   If the initial depth map estimation for coarse voxels is incorrect, it leads to inaccurate guidance for coarse geometry and errors in background regions with nearer initial depths [S1].
*   Mitigation involves dilating and pruning voxels before optimization, but postprocessing may still be required to remove spurious artifacts [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_binoctree_sampling(ray_origin, ray_direction, binoctree):
    # Step 1 & 2: Binoctree pre-build and subdivision are performed offline
    # from input depth maps, subdividing spherical space by solid angle and distance [S1].
    
    # Step 3: Baseline sphere sampling (32 samples)
    sphere_samples = _uniform_ray_samples(ray_origin, ray_direction, count=32)
    
    # Step 4: Coarse sphoxel sampling (32 samples)
    coarse_sphoxels = binoctree.query_coarse_sphoxels(ray_origin, ray_direction)
    coarse_samples = []
    for sphoxel in coarse_sphoxels:
        coarse_samples.extend(_uniform_ray_samples(sphoxel.origin, sphoxel.direction, count=32))
        
    # Step 5: Fine sphoxel sampling (64 samples), replacing importance sampling
    fine_sphoxels = binoctree.query_fine_sphoxels(ray_origin, ray_direction)
    fine_samples = []
    for sphoxel in fine_sphoxels:
        fine_samples.extend(_uniform_ray_samples(sphoxel.origin, sphoxel.direction, count=32))
        
    # Combine and enforce the constant budget of 128 samples per ray [S1]
    all_samples = sphere_samples + coarse_samples + fine_samples
    return all_samples[:128]

def _uniform_ray_samples(origin, direction, count):
    # Returns `count` points evenly spaced along the ray segment
    return [origin + direction * (i / count) for i in range(1, count + 1)]
```

## Operating characteristics
*   **Time Complexity:** Depends on the depth of the binoctree and the number of intersected sphoxels. Pre-building the tree is an offline cost [S1].
*   **Memory Complexity:** Proportional to the number of nodes in the binoctree [S1].
*   **Performance:** Yields more significant improvements in surface reconstruction accuracy compared to direct depth supervision (NeuS-facto-D) [S1].
*   **Strengths:** Conservatively sets bounds upon depth, relying on other losses to optimize surface location, reducing inaccuracies from noisy depth inputs [S1]. Effective for small-baseline omnidirectional data [S1].
*   **Limitations:** Sensitive to initial depth map errors; concave region reconstruction may be challenging due to optimization landscape minima [S1]. Requires postprocessing to remove artifacts from incorrect coarse voxel initialization [S1].

## Background
Adaptive Binoctree Sampling was introduced in the OmniSDF paper (2024) for scene reconstruction using omnidirectional signed distance functions [S1]. It addresses the challenges of optimizing neural implicit representations for large unbounded scenes from omnidirectional video [S1].

## Sources
[S1] OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees, https://doi.org/10.1109/cvpr52733.2024.01912, fetched 2026-10-26
