# Multiresolution LAO Implementation
## Overview
This method implements Local Ambient Occlusion (LAO) within a multiresolution volume rendering framework to optimize performance and memory usage [S1, unofficial]. It solves the problem of high computational cost in volumetric occlusion estimation by adapting the sampling density and data resolution to the local complexity of the transfer function (TF) domain [S1, unofficial]. Unlike fixed-resolution approaches, it prioritizes blocks with high TF variation for higher detail and uses lower sampling density for coarser blocks, reducing the number of ray integrals required without significantly degrading image quality [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A regular linear volume dataset [S1, unofficial].
*   A Transfer Function (TF) mapping scalar values to color and opacity [S1, unofficial].
*   Rendering parameters: target memory limit, minimum/maximum LOD constraints, number of ray directions $K$ [S1, unofficial].

**Outputs:**
*   A final ambient light intensity volume texture used in the rendering pass [S1, unofficial].
*   A multiresolution packed volume texture containing the selected LODs [S1, unofficial].

### Data Structures

**1. Packed 3D Texture**
*   **Layout:** Contains volume data for all LODs ($16^3, 8^3, 4^3, 2^3, 1^3$) organized into blocks [S1, unofficial].
*   **Boundary Handling:** No boundary voxel replication [S1, unofficial]. Uses interblock interpolation when required [S1, unofficial].
*   **Interpolation Note:** Interblock interpolation is **not** used during LAO computations to avoid excessive texture lookups. Minor artifacts may result from this limitation [S1, unofficial].

**2. Forward Mapping Index Texture ($V \rightarrow P$)**
*   **Purpose:** Maps volume coordinates $V$ to packed texture coordinates $P$ [S1, unofficial].
*   **Size:** Same size as the number of blocks in 3D [S1, unofficial].
*   **Content:** For each block, stores the 3D offset and the size (LOD) of the block in the packed texture [S1, unofficial].

**3. Reverse Mapping Index Texture ($P \rightarrow V$)**
*   **Purpose:** Maps packed texture coordinates $P$ to volume coordinates $V$ [S1, unofficial].
*   **Size:** Restricted to be 64 times smaller than the packed volume [S1, unofficial].
*   **Constraint:** Achieved by limiting the minimum LOD for nonempty blocks to $4^3$ voxels. If a voxel covers an entire block, the reverse map would otherwise need to be as large as the packed volume [S1, unofficial].

**4. Ambient Light Texture**
*   **Purpose:** Holds the accumulated emissive color and ambient light for each voxel [S1, unofficial].
*   **Layout:** Same dimensions and multiresolution layout as the packed volume texture [S1, unofficial].
*   **Initialization:** $A^0 = 0$ [S1, unofficial].

### Algorithm Steps

1.  **Preprocessing (Block Division & LOD Selection):**
    *   Divide the regular linear volume into blocks of typically $16^3$ voxels [S1, unofficial].
    *   Encode each block with all possible LODs ($8^3, 4^3, 2^3, 1^3$) [S1, unofficial].
    *   Select the resolution for each block based on TF domain variation:
        *   **High variation:** Prioritize high LOD [S1, unofficial].
        *   **Medium/Low variation:** Use lower LOD [S1, unofficial].
        *   **Empty blocks:** Skip completely [S1, unofficial].
    *   Update this selection when the TF changes or the volume is cropped [S1, unofficial].

2.  **Packing:**
    *   Pack the selected LOD data into the single Packed 3D Texture [S1, unofficial].
    *   Populate the Forward Mapping Index Texture with offsets and sizes [S1, unofficial].
    *   Populate the Reverse Mapping Index Texture (limited to min LOD $4^3$) [S1, unofficial].

3.  **Incremental LAO Pipeline:**
    *   Create the Ambient Light Texture (initialized to zero) [S1, unofficial].
    *   Map volume slices one by one as rendering targets of a framebuffer object [S1, unofficial].
    *   For each pass, render a quad over the entire framebuffer where each pixel maps to one voxel [S1, unofficial].
    *   **Ray Direction Selection:** Choose one or more ray directions per pass. Typically, one direction per frame is used for interactivity [S1, unofficial]. Directions are distributed uniformly using shapes like a cube, octahedron, or icosahedron [S1, unofficial].
    *   **Coordinate Mapping:**
        *   Use the fragment's framebuffer location and current slice $z$-offset [S1, unofficial].
        *   Apply Reverse Mapping ($P \rightarrow V$) to determine the voxel location $V$ in volume coordinates [S1, unofficial].
    *   **Ray Integral Computation:**
        *   Compute the LAO integral along the chosen ray direction [S1, unofficial].
        *   **Adaptive Sampling:** Adjust sampling density along the ray based on the block's resolution. Lower resolution blocks use larger step lengths to optimize the number of steps. Fixed sampling density relative to the LOD is avoided as it may miss important structures [S1, unofficial].
        *   For each sample point, use Forward Mapping ($V \rightarrow P$) to perform texture indirection into the Packed 3D Texture [S1, unofficial].
        *   Do **not** use interblock interpolation during this step [S1, unofficial].
    *   **Accumulation:**
        *   Update the Ambient Light Texture using the incremental blend operation. Let $A_k$ be the intensity contribution from the current ray direction $k$, and $A^{k-1}$ be the accumulated intensity from previous directions. The new accumulated intensity $A^k$ is:
            $$A^k = \frac{1}{k} \cdot A_k + \left(1 - \frac{1}{k}\right) \cdot A^{k-1}$$
        *   This is implemented using the OpenGL blend operation [S1, unofficial].

4.  **Completion:**
    *   Repeat the pipeline for all $K$ ray directions [S1, unofficial].
    *   The final ambient light intensity volume is used in the subsequent rendering pass [S1, unofficial].
    *   Interblock interpolation can be applied after interaction stops if discontinuity artifacts are visible [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multiresolution_lao(volume_data, transfer_function, num_ray_directions):
    # 1. Preprocessing: Divide volume into blocks of typically 16^3 voxels
    # Encode each block with all LODs (8^3, 4^3, 2^3, 1^3)
    # Select LOD per block based on TF domain variation:
    #   high variation -> high LOD, medium/low -> low LOD, empty -> skip
    # Update selection when TF changes or volume is cropped
    blocks = []  # Not given in the sources.
    selected_lods = {}  # Not given in the sources.

    # 2. Packing: Pack selected LOD data into a single 3D texture
    # Populate Forward Mapping Index Texture (V -> P) with 3D offset and size per block
    # Populate Reverse Mapping Index Texture (P -> V), limited to min LOD 4^3
    packed_texture = []  # Not given in the sources.
    forward_map = {}  # Not given in the sources.
    reverse_map = {}  # Not given in the sources.

    # 3. Initialize Ambient Light Texture (same layout as packed texture)
    ambient_texture = []  # Not given in the sources.
    for i in range(len(ambient_texture)):
        ambient_texture[i] = 0.0  # A^0 = 0

    # 4. Generate uniform ray directions (e.g., cube, octahedron, icosahedron)
    ray_directions = []  # Not given in the sources.

    # 5. Incremental Rendering Loop
    for k, direction in enumerate(ray_directions, start=1):
        # Map slices one by one as rendering target of framebuffer object
        for z_slice in range(volume_depth):
            # Render quad over entire framebuffer; each pixel maps to one voxel
            # Get fragment coordinates (pixel -> packed texture coord P)
            P = get_fragment_packed_coords()  # Not given in the sources.

            # Reverse map P -> V to determine voxel location in volume coordinates
            V = reverse_map[P]

            # Compute LAO integral for this ray direction
            # Adaptive sampling: adjust step length based on block resolution
            # Not given in the sources.
            step_size = compute_adaptive_step(V, selected_lods)  # Not given in the sources.

            lao_contribution = 0.0
            current_pos = V
            while current_pos is within volume bounds:
                # Forward map V_sample -> P_sample for texture indirection
                P_sample = forward_map[current_pos]  # Not given in the sources.

                # Sample packed texture (no interblock interpolation)
                sample_value = packed_texture[P_sample]  # Standard texture lookup [G]

                # Compute occlusion weight based on sample value and distance
                # Not given in the sources.
                weight = compute_lao_weight(sample_value, current_pos, V)  # Not given in the sources.
                lao_contribution += weight

                current_pos = current_pos + direction * step_size

            # Accumulate into ambient texture using incremental blend formula
            # A^k = (1/k) * A_k + (1 - 1/k) * A^{k-1}
            current_ambient = ambient_texture[P]  # Standard texture lookup [G]
            new_ambient = (1.0 / k) * lao_contribution + (1.0 - 1.0 / k) * current_ambient
            ambient_texture[P] = new_ambient

    return ambient_texture
```

### Parameters and Edge Cases
*   **Typical Block Size:** $16^3$ voxels [S1, unofficial].
*   **LODs:** $16^3, 8^3, 4^3, 2^3, 1^3$ [S1, unofficial].
*   **Minimum LOD for Non-empty Blocks:** $4^3$ (to allow 64x smaller reverse map) [S1, unofficial].
*   **Ray Directions:** Uniformly distributed using cube, octahedron, or icosahedron shapes [S1, unofficial].
*   **Edge Case - Empty Blocks:** Skipped entirely in LOD selection and packing [S1, unofficial].
*   **Edge Case - Interpolation:** Interblock interpolation is disabled during LAO computation to save texture lookups, potentially causing minor artifacts at block boundaries [S1, unofficial].
*   **Pitfall - Fixed Sampling:** Using a sampling density fixed to the LOD can miss important structures. Adaptive step lengths are required [S1, unofficial].

## Subtopics

### [Multi-resolution Ambient Occlusion](23959-multi-resolution-ambient-occlusion.md)
Multi-resolution Ambient Occlusion is a stencil-based, screen-space technique that optimizes rendering performance by selectively computing high-precision ambient occlusion only in geometrically complex areas (high concave curvature) while using lower precision for flat or convex regions. It distinguishes itself from standard screen-space methods by decoupling the resolution of the occlusion calculation from the screen resolution, using curvature and depth discontinuity metrics to drive a multi-layered stencil buffer that gates the computation.

## Operating characteristics

**Time Complexity:**
*   Depends on the number of ray directions $K$ and the number of non-empty blocks [S1, unofficial].
*   Adaptive sampling reduces the number of steps for lower-resolution blocks, improving performance [S1, unofficial].
*   Incremental update allows for interactive feedback, as results improve over frames [S1, unofficial].

**Memory Complexity:**
*   Dominated by the Packed 3D Texture and the two index textures [S1, unofficial].
*   Memory usage is optimized by skipping empty blocks and using lower LODs for low-variation blocks [S1, unofficial].
*   The reverse map is limited to 1/64th the size of the packed volume due to the $4^3$ minimum LOD constraint [S1, unofficial].

**Strengths:**
*   Significant performance gain due to data reduction from LOD selection [S1, unofficial].
*   Adaptive sampling optimizes the trade-off between accuracy and speed [S1, unofficial].
*   Incremental update supports user interaction [S1, unofficial].

**Limitations:**
*   Discontinuities may appear at block boundaries if interblock interpolation is not used in LAO computation [S1, unofficial].
*   Requires preprocessing to build the multiresolution structure [S1, unofficial].
*   LOD selection depends on the TF, requiring updates if the TF changes [S1, unofficial].

## Background

This method is described in the paper "Local Ambient Occlusion in Direct Volume Rendering" [S1, unofficial]. It builds upon the Local Ambient Occlusion (LAO) technique and extends it with a multiresolution framework inspired by Kraus and Ertl [35] and Ljung et al. [33]. The approach aims to balance image quality and performance by adapting the resolution and sampling density to the visual importance of volume regions [S1, unofficial].

## Sources

[S1] Local Ambient Occlusion in Direct Volume Rendering, https://www.diva-portal.org/smash/get/diva2:321233/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
