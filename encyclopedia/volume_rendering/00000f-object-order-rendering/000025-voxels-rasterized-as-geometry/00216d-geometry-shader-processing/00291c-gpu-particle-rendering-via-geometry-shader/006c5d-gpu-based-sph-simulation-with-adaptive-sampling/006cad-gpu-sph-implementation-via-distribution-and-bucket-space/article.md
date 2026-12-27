# GPU SPH Implementation via Distribution and Bucket Space

Also called: Bucket Space Texture SPH, Distribution-based SPH, GPU SPH

## Overview
This method implements Smoothed Particle Hydrodynamics (SPH) on the GPU by inverting the standard gathering computation into a distribution process, effectively treating particle interactions as 3D splatting [S1]. It solves the parallelization bottleneck of neighbor searches by mapping particles to a 3D grid (bucket space) and accumulating contributions via texture storage, enabling adaptive sampling (splitting and merging) directly within the rendering pipeline [S1]. Unlike gathering methods that require explicit neighbor lists, this approach leverages the GPU's rasterization and fragment accumulation capabilities to handle density and force calculations in parallel [S1].

## How it works

### Inputs and Outputs
*   **Inputs:** Particle attributes (position, velocity, density, mass) stored in vertex buffers; smoothing length $h$; time step $\Delta t$; bucket space resolution [S1].
*   **Outputs:** Updated particle attributes in vertex buffers; rendered fluid visualization [S1].

### Data Structures
The implementation relies on specific GPU memory structures to facilitate the distribution and merging processes [S1]:

1.  **Bucket Space:** A 3D grid covering the simulation space. Each particle is mapped to the closest voxel. Physical attributes (position, velocity, density, mass) are stored in the closest voxel. Original attributes are stored, not voxelized values, to avoid discretization errors in the mapping process [S1].
2.  **Slice Space Texture:** The 3D bucket space grid is interpreted as a stack of 2D slices along the Y-axis, combined into a big 2D texture [S1].
3.  **Vertex Buffers ($V_1, V_2$):** Two dynamic vertex buffers are used for double-buffering. $V_1$ stores original particles, $V_2$ stores the new set after adaptive sampling in the geometry shader. Buffers are swapped for the next time step [S1].
4.  **Textures ($TB_1, TB_2$):** $TB_1$ is an accumulation buffer for mapping particles to voxels. $TB_2$ stores normalized results after merging [S1].
5.  **Texture $TID$:** A primitive ID texture storing unique primitive IDs for each particle, used to identify obsolete particles after merging [S1].

### Simulation Stages
The simulation proceeds in four passes per time step [S1]:

#### 1. Distributing Particles
Each particle is rasterized as one texel in the bucket slice space texture $TB_1$ [S1].
*   **Mapping:** Particles are mapped to their closest voxel in the bucket space [S1].
*   **Accumulation:** If multiple particles map to the same texel, their attributes are accumulated using mass as the weight [S1]. Mass accumulates to $\sum m_i$, and other attributes $A$ (density, velocity) accumulate as $\sum m_i A_i$ [S1].
*   **ID Recording:** The unique primitive ID of each particle is computed and recorded in texture $TID$ using `SV_PrimitiveID` or `SV_VertexID` [S1].

#### 2. Merging Particles
This is an image processing pass to normalize the attributes of merged particles and output results to texture $TB_2$ [S1].
*   **Normalization:** The accumulated attributes are divided by the accumulated mass [S1].
    *   Normalized Density: $\rho_{new} = \frac{\sum m_i \rho_i}{\sum m_i}$ [S1].
    *   Normalized Velocity: $\mathbf{v}_{new} = \frac{\sum m_i \mathbf{v}_i}{\sum m_i}$ [S1].
*   The result is written to $TB_2$ [S1].

#### 3. 3D Splatting (Interaction)
The 3D splat is decomposed into a set of 2D splats in the geometry shader [S1].
*   **Decomposition:** A 3D spherical splat centered at particle position $\mathbf{p}$ with smoothing length $h$ is intersected with the 2D slices of the bucket space, forming multiple 2D splats with varying radii [S1].
*   **Contribution:** The contribution from the particle to its neighbors (covered by the 2D splats) is computed and accumulated at the corresponding texels of the neighbors in the accumulation buffer [S1].

#### 4. Updating and Splitting Particles
This pass updates particle attributes and performs adaptive sampling [S1].
*   **Update:** Attributes are computed in the vertex shader based on values stored in the textures [S1].
*   **Obsolete Particle Removal:** Particles are compared against the ID recorded in $TID$. The depth test function is set to pass all fragments so only the last written fragment is kept for a single texel in $TID$. Particles whose ID does not match the value in $TID$ are discarded as obsolete [S1].
*   **Splitting:** Performed in the geometry shader at the end of the time step, after attributes are updated. The output is directed to vertex buffer $V_2$ via the stream-output stage [S1].

### Adaptive Sampling Parameters

#### Splitting Threshold
Splitting is performed if a particle's mass $m$ is greater than a threshold $\varepsilon_m$. The threshold is derived to ensure that sub-particles do not map to the same voxel, violating the resolution limit [S1]. The condition is:

$$ \varepsilon_m \geq \rho \left( \frac{\sqrt{9/8s}}{\alpha \sigma} \right)^3 \quad (9) $$

Where:
*   $\varepsilon_m$: Minimum mass for splitting [S1].
*   $\rho$: Density [S1].
*   $s$: Smoothing length (or related spatial scale) [S1].
*   $\alpha, \sigma$: Constants defined in the source [S1].

#### Merging Strategy
Merging is applied to "inner" particles to reduce particle count [S1].
*   **Mapping Rule:** Inner particles are mapped to the closest voxel with **even coordinates** in the bucket space, rather than the absolute closest voxel. This groups nearby inner particles into the same voxel for merging [S1].
*   **Collision Handling:** Sub-particles from different parent particles or non-inner particles may map to the same voxel, exceeding the resolution limit. This is rare due to the sensitivity of pressure forces to density changes. The strategy is to merge them into a single particle [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simulate_step(V1, V2, TB1, TB2, TID, bucket_dims, voxel_size, smoothing_length, alpha, sigma):
    # Pass 1: Distributing Particles
    TB1.clear()  # Initialize accumulation buffer
    for p in V1:
        # Map particle position to closest voxel coordinates
        vx = int(p.pos.x / voxel_size)
        vy = int(p.pos.y / voxel_size)
        vz = int(p.pos.z / voxel_size)
        voxel = (vx, vy, vz)

        # Accumulate attributes in TB1 using mass weighting
        TB1[voxel].mass += p.mass
        TB1[voxel].density_weighted += p.mass * p.density
        TB1[voxel].velocity_weighted += p.mass * p.velocity

        # Record unique ID in TID (overwrites, simulating depth test keeping last fragment)
        TID[voxel] = p.primitive_id

    # Pass 2: Merging Particles
    # Normalize accumulated attributes in TB1 and write to TB2
    for voxel in TB1:
        if TB1[voxel].mass > 0:
            TB2[voxel].density = TB1[voxel].density_weighted / TB1[voxel].mass
            TB2[voxel].velocity = TB1[voxel].velocity_weighted / TB1[voxel].mass
            TB2[voxel].mass = TB1[voxel].mass
        else:
            TB2[voxel].mass = 0

    # Pass 3: 3D Splatting (Interaction)
    # Decompose 3D splat into 2D splats and accumulate contributions
    for p in V1:
        # Decompose spherical influence region into 2D slices along Y
        y_min = int((p.pos.y - smoothing_length) / voxel_size)
        y_max = int((p.pos.y + smoothing_length) / voxel_size)
        for y in range(y_min, y_max + 1):
            dy = (y + 0.5) * voxel_size - p.pos.y
            r2 = smoothing_length**2 - dy**2
            if r2 <= 0:
                continue
            r = r2**0.5
            # Accumulate contribution to neighbors covered by this 2D slice
            x_min = int((p.pos.x - r) / voxel_size)
            x_max = int((p.pos.x + r) / voxel_size)
            z_min = int((p.pos.z - r) / voxel_size)
            z_max = int((p.pos.z + r) / voxel_size)
            for x in range(x_min, x_max + 1):
                for z in range(z_min, z_max + 1):
                    dx = (x + 0.5) * voxel_size - p.pos.x
                    dz = (z + 0.5) * voxel_size - p.pos.z
                    dist2 = dx**2 + dz**2 + dy**2
                    if dist2 <= smoothing_length**2:
                        # Accumulate SPH kernel contribution [G]
                        TB1[(x, y, z)].contribution += p.mass * kernel_value

    # Pass 4: Updating and Splitting
    V2.clear()
    for p in V1:
        # Map to voxel to check TID
        vx, vy, vz = int(p.pos.x / voxel_size), int(p.pos.y / voxel_size), int(p.pos.z / voxel_size)
        stored_id = TID[(vx, vy, vz)]

        # Discard obsolete particles by comparing ID with TID
        if p.primitive_id != stored_id:
            continue

        # Update attributes from textures
        p.density = TB2[(vx, vy, vz)].density
        p.velocity = TB2[(vx, vy, vz)].velocity
        p.mass = TB2[(vx, vy, vz)].mass

        # Splitting Check
        epsilon_m = p.density * (( (9 / (8 * smoothing_length))**0.5 ) / (alpha * sigma))**3
        if p.mass > epsilon_m:
            # Splitting logic not detailed in sources [S1]
            pass
        else:
            V2.add(p)

    # Swap buffers for next step
    V1, V2 = V2, V1
```

## Operating characteristics

*   **Time Complexity:** The method avoids $O(N^2)$ neighbor searches. The distribution and splatting steps are proportional to the number of particles $N$ and the number of voxels covered by the smoothing kernel. The merging step is proportional to the number of voxels. Overall complexity is closer to $O(N)$ with a small constant factor dependent on kernel support and grid resolution [S1].
*   **Memory Complexity:** Requires storage for two vertex buffers, two accumulation textures ($TB_1, TB_2$), and one ID texture ($TID$). The size of textures is determined by the bucket space resolution, which must be sufficient to cover the simulation domain [S1].
*   **Strengths:** Highly parallelizable on GPU due to distribution-based approach [S1]. Adaptive sampling reduces particle count in dense regions while maintaining resolution in sparse regions [S1]. No explicit neighbor list construction required [S1].
*   **Limitations:** Resolution limited by bucket space grid size. If particles are too close, they may map to the same voxel, requiring merging (which can introduce artifacts if not handled carefully) [S1]. 3D splatting must be decomposed into 2D slices, adding complexity to the geometry shader [S1]. Precision issues may arise from floating-point accumulation in textures [G].
*   **When to Use:** Suitable for real-time fluid simulation on GPUs where adaptive resolution is beneficial and explicit neighbor search is a bottleneck [S1].
*   **When Not to Use:** When extremely high precision in particle positions is required without grid quantization, or when the simulation domain is very large relative to particle count (sparse), making the bucket space texture memory inefficient [S1].

## Background

This method was introduced in the paper "Adaptive Sampling and Rendering of Fluids on the GPU" (2008) [S1]. It addresses the limitations of standard SPH on GPUs, particularly the inefficiency of gathering-based neighbor searches. By converting the computation to a distribution process and utilizing a bucket space texture data structure, it enables efficient adaptive sampling (splitting and merging) directly within the graphics pipeline. The approach builds on techniques from point-based graphics for 3D splatting decomposition [S1].

## Sources

[S1] Adaptive Sampling and Rendering of Fluids on the GPU, https://doi.org/10.2312/vg/vg-pbg08/137-146, fetched 2026-10-26
