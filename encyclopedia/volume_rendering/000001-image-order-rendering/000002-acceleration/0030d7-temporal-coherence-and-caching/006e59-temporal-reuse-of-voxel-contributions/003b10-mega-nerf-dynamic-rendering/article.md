# Mega-NeRF-Dynamic Rendering
Also called: Dynamic Octree Caching, Temporal Coherence Rendering

## Overview
Mega-NeRF-Dynamic is an interactive rendering method for large-scale Neural Radiance Fields (NeRFs) that exploits temporal coherence in fly-through sequences by dynamically expanding and reusing a sparse voxel octree cache across frames [S1]. Unlike fixed-resolution caching methods such as Plenoctree, which limit image fidelity due to static voxel grids, this method adapts the octree resolution based on the current camera position, allowing for high-resolution rendering of vast scenes while minimizing latency [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained Mega-NeRF model (composed of spatially partitioned MLPs), a camera trajectory (fly-through), and a precomputed coarse cache.
*   **Output:** A sequence of rendered images with high visual fidelity and low latency.

**Data Structures:**
*   **Sparse Voxel Octree:** Stores precomputed opacity and color (radiance) values. The tree is not fixed; it expands dynamically.
*   **Octree Weights:** Stored in the octree nodes to guide ray sampling, providing a high-quality estimate of scene geometry [S1].

**Parameters:**
*   **Initial Cache Level:** The method begins with a coarse cache. In the source evaluation, an 8-level octree was used [S1].
*   **Transmittance Threshold:** Sampling terminates when accumulated transmittance falls below a certain threshold [S1].
*   **Refinement Rounds:** Additional rounds of model sampling are performed after the initial view to refine the image [S1].

**Steps:**
1.  **Precompute Coarse Cache:** Precompute a coarse cache of opacity and color into a sparse voxel octree. This serves as the initial approximation of the scene [S1].
2.  **Dynamic Expansion:** During interactive visualization, dynamically subdivide the octree based on the current camera position. This contrasts with fixed octrees used in methods like Plenoctree [S1].
3.  **Initial View Generation:** Use the cached outputs from the expanded octree to produce an initial view of the current frame [S1].
4.  **Refinement:** Perform additional rounds of model sampling to refine the image. Store these new, higher-fidelity values into the octree cache [S1].
5.  **Temporal Reuse:** For the next frame, reuse the expanded octree from the previous frame. Due to temporal coherence, only incremental work is required to maintain quality [S1].
6.  **Guided Sampling:** Perform a final round of guided ray sampling in a single pass. Use the weights stored in the octree to place samples near surfaces of interest, skipping empty spaces. This replaces the traditional two-stage hierarchical sampling [S1].
7.  **Termination:** Accumulate transmittance along the ray and end sampling after a certain threshold is reached to accelerate the process [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(camera, prev_octree, nerf_model):
    # Step 2: Dynamic Expansion
    # Subdivide the octree based on current camera position
    current_octree = dynamic_expand(prev_octree, camera.position)
    
    # Step 3: Initial View
    # Use cached outputs to produce initial view
    initial_image = render_from_cache(current_octree, camera)
    
    # Step 4: Refinement
    # Perform additional rounds of model sampling
    # Store new values in the cache
    refined_octree = refine_octree(current_octree, camera, nerf_model)
    
    # Step 6 & 7: Guided Sampling
    # Single pass using octree weights
    final_image = zeros_like(initial_image)
    for each pixel (u, v):
        ray = camera.generate_ray(u, v)
        transmittance = 1.0
        color = vec3(0.0)
        
        # Guided sampling near surfaces of interest
        # Skip empty spaces using octree weights
        samples = guided_sample(ray, refined_octree)
        
        for sample in samples:
            if transmittance < threshold:
                break
            # Query NeRF for color and opacity
            c_sample, o_sample = nerf_model.query(sample.position)
            weight = transmittance * (1.0 - exp(-o_sample * sample.distance))
            color += weight * c_sample
            transmittance *= exp(-o_sample * sample.distance)
            
        final_image[u, v] = color
        
    return final_image, refined_octree
```

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Generating an 8-level octree requires 1-12 GB of memory. Adding a single level increases processing time to 10 hours and octree size to 55 GB, which may exceed GPU capacity [S1].
*   **Underground Regions:** The method avoids querying underground regions by terminating rays near ground level, which improves sampling efficiency [S1].

## Operating characteristics
*   **Time Complexity:** Precomputing an 8-level octree takes approximately 1 hour. Adding a level increases time to 10 hours [S1]. Interactive rendering is significantly faster than standard ray sampling (which takes over 2 minutes for 720p) [S1].
*   **Memory Complexity:** 1-12 GB for an 8-level octree; up to 55 GB for a 9-level octree [S1].
*   **Strengths:** Preserves visual fidelity, minimizes additional processing time beyond training, and accelerates rendering for large-scale scenes [S1].
*   **Limitations:** High memory requirements for deep octrees; limited to scenes where temporal coherence is strong (fly-throughs) [S1].
*   **When to Use:** Interactive fly-throughs of large-scale scenes where high resolution is required and camera movement is smooth [S1].
*   **When Not to Use:** Scenes with rapid, non-continuous camera changes or where memory is severely constrained [S1].

## Background
Mega-NeRF-Dynamic was introduced in the paper "Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly-Throughs" [S1]. It addresses the limitations of existing fast NeRF renderers like Plenoctree, which use fixed octrees that limit resolution [S1]. The method was designed for search-and-rescue use cases requiring high fidelity and low latency [S1].

## Sources
[S1] Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly- Throughs, https://doi.org/10.1109/cvpr52688.2022.01258, fetched 2026-10-26
