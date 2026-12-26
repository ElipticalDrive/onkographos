# Training Pipeline Consistency

Also called: Simulated finite grid approach, Training-time block rendering

## Overview
Training Pipeline Consistency is a strategy to minimize the discrepancy between the training and inference phases of block-based volume rendering by enforcing the identical rendering pipeline during both stages [S1]. It solves the problem where training with a continuous, global coordinate system leads to artifacts or quality degradation when the model is deployed in a constrained, block-based rendering environment [S1]. It sets itself apart from standard neural rendering methods by explicitly simulating the discrete, hardware-bound constraints of the target rendering hardware during the optimization process [S1].

## How it works
The method ensures that the data flow, sampling logic, and integration order during training are identical to those used in the final web-based rendering stage [S1].

**Inputs and Outputs:**
*   **Input:** Camera ray $\boldsymbol{r}(t)$, scene bounding box, block partitioning parameters, proposal MLPs $\psi^k$, attribute MLPs $f^k$ for each block $k$, and a sampling step size [S1].
*   **Output:** Final rendered color and opacity for the ray [S1].

**Data Structures:**
*   **Blocks ($B_k$):** The scene is partitioned into spatial blocks, each with an associated proposal MLP $\psi^k$ and attribute MLP $f^k$ [S1].
*   **Ray Samples:** Points sampled along the ray $\boldsymbol{r}(t)$ between near and far boundaries [S1].

**Numbered Steps:**
1.  **Uniform Sampling:** For a given ray $\boldsymbol{r}(t)$, uniformly sample points between the near and far boundaries defined by the scene’s bounding box [S1].
2.  **Block Determination:** For each sample point, determine which block $B_k$ it resides in using an xy-coordinate projection, referred to as Eq. (4) in the source [S1].
3.  **Proposal Sampling:** Query the proposal MLP $\psi^k$ corresponding to the determined block $B_k$ to sample probability distributions along the ray [S1].
4.  **Attribute Querying:** Query the attribute MLP $f^k$ corresponding to block $B_k$ to obtain the rendering attributes for the sample points [S1].
5.  **Sequential Rendering:** Render each block sequentially to obtain the color and opacity for the ray in $B_k$ [S1].
6.  **Final Composition:** Use Eq. (5) to derive the final rendering result by combining the block contributions [S1].

**Formulas:**
*   **Block Assignment (Eq. 4):** $k = \lfloor (x, y) / \text{block\_size} \rfloor$ projects the 3D sample coordinates onto the 2D block grid to identify the active block $B_k$ [S1].
*   **Volumetric Compositing (Eq. 5):** $C = \sum_{i} c_i \alpha_i \prod_{j < i} (1 - \alpha_j)$ accumulates color $c_i$ and opacity $\alpha_i$ across samples within each block, preserving depth order [S1].

**Parameters:**
*   **Sampling Step Size:** Not given in the sources [S1].
*   **Loss Weights:** The training loss includes $\lambda_1 \mathcal{L}_{\text{s3im}}$, $\lambda_2 \mathcal{L}_{\text{prop}}$, $\lambda_3 \mathcal{L}_{\text{dist}}$, $\lambda_4 \mathcal{L}_{\text{s}}$, and $\lambda_5 \mathcal{L}_{\text{opacity}}$ [S1]. Specific values for $\lambda_i$ are not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on simulating quantization during training to mimic discrete texture lookups [S1]. Failure to accurately simulate this can lead to a gap between training and rendering [S1].
*   **Boundaries:** The method assumes a well-defined scene bounding box for uniform sampling [S1]. Rays missing the bounding box must be handled early to avoid division-by-zero or invalid intersections [G].
*   **Block Assignment:** The block determination (Eq. 4) must be consistent between training and rendering [S1]. Blocks must be processed in strict depth order along the ray to maintain correct occlusion and alpha compositing [G].

**Pseudocode:**
```python
import math

def render_ray_consistent(ray_origin, ray_direction, bbox_min, bbox_max, block_size, proposal_mlps, attribute_mlps, step_size):
    """
    Renders a ray using the same pipeline as the training stage to ensure consistency.
    
    Args:
        ray_origin: 3D array/tuple of ray origin coordinates.
        ray_direction: 3D array/tuple of ray direction vector.
        bbox_min: 3D array/tuple of bounding box minimum coordinates.
        bbox_max: 3D array/tuple of bounding box maximum coordinates.
        block_size: Width/height of each spatial block.
        proposal_mlps: Dictionary mapping block index to proposal MLP function.
        attribute_mlps: Dictionary mapping block index to attribute MLP function.
        step_size: Distance between consecutive sample points.
        
    Returns:
        final_color: Rendered color for the ray.
        final_opacity: Rendered opacity for the ray.
    """
    # Step 1: Compute ray-box intersection to find valid t range
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if abs(ray_direction[i]) > 1e-6:
            t1 = (bbox_min[i] - ray_origin[i]) / ray_direction[i]
            t2 = (bbox_max[i] - ray_origin[i]) / ray_direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        else:
            if ray_origin[i] < bbox_min[i] or ray_origin[i] > bbox_max[i]:
                return [0.0, 0.0, 0.0], 0.0
                
    t_near = max(t_min, 0.0)
    t_far = t_max
    if t_near >= t_far:
        return [0.0, 0.0, 0.0], 0.0

    # Generate sample points and assign blocks
    samples = []
    t = t_near
    while t <= t_far:
        point = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        # Step 2: Determine block Bk using xy-coordinate projection
        col = int((point[0] - bbox_min[0]) / block_size)
        row = int((point[1] - bbox_min[1]) / block_size)
        width = int((bbox_max[0] - bbox_min[0]) / block_size)
        block_idx = row * width + col
        samples.append((t, point, block_idx))
        t += step_size

    if not samples:
        return [0.0, 0.0, 0.0], 0.0

    # Group samples by block, preserving depth order
    blocks = {}
    for t_val, point, b_idx in samples:
        if b_idx not in blocks:
            blocks[b_idx] = []
        blocks[b_idx].append((t_val, point))

    # Sort blocks by their first encountered depth along the ray
    sorted_blocks = sorted(blocks.keys(), key=lambda b: blocks[b][0][0])

    final_color = [0.0, 0.0, 0.0]
    alpha_accum = 0.0

    for b_idx in sorted_blocks:
        block_samples = blocks[b_idx]
        proposal_mlp = proposal_mlps[b_idx]
        attribute_mlp = attribute_mlps[b_idx]

        # Step 3 & 4: Query MLPs
        points = [p for _, p in block_samples]
        proposal_weights = proposal_mlp(points) # [G] Modulates sampling density per point
        attributes = attribute_mlp(points) # Returns [R, G, B, density]

        # Step 5: Render block sequentially
        for i, (t_val, point) in enumerate(block_samples):
            # Calculate delta_t
            delta_t = step_size

            # Convert density to opacity
            density = attributes[i][3]
            alpha = 1.0 - math.exp(-density * delta_t * proposal_weights[i])

            # Compositing
            weight = alpha * (1.0 - alpha_accum)
            final_color[0] += weight * attributes[i][0]
            final_color[1] += weight * attributes[i][1]
            final_color[2] += weight * attributes[i][2]
            alpha_accum += weight

            if alpha_accum >= 1.0:
                break

    return final_color, alpha_accum
```

## Subtopics

### MERF Rendering Pipeline
A memory-optimized rendering pipeline that combines a low-resolution sparse voxel representation with high-resolution 2D triplanes, bridging training and rendering by simulating grid and quantization constraints during training [S1]. It reduces memory requirements compared to SNeRG by replacing the dense 3D voxel grid with a hybrid sparse voxel and 2D triplane representation [S1]. During training, it simulates a finite grid approach by querying MLPs at virtual grid corners instead of continuous coordinates, and simulates quantization to closely mimic the discrete texture lookup behavior of the actual rendering pipeline [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** The MERF variant reduces memory requirements compared to SNeRG by using a hybrid sparse voxel and 2D triplane representation [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** The method scales to large scenes using a block and Level-of-Detail (LOD) strategy [S1].
*   **Strengths:** Minimizes the gap between training and rendering quality by ensuring pipeline consistency [S1]. The MERF variant offers significant memory reduction [S1].
*   **Limitations:** The block-based approach is constrained by web texture unit limits, requiring sequential rendering [Parent].
*   **When to use:** When deploying neural radiance fields on web platforms where training-inference consistency is critical for quality, and hardware constraints (e.g., texture unit limits) require block-based rendering [S1, Parent].

## Background
The method is introduced in the paper "City-on-Web: Real-Time Neural Rendering of Large-Scale Scenes on the Web" [S1]. It was developed to address the limitations of existing methods like SNeRG, which demand substantial memory [S1].

## Sources
[S1] City-on-Web: Real-Time Neural Rendering of Large-Scale Scenes on the Web, https://doi.org/10.1007/978-3-031-72970-6_22, fetched 2026-10-26
