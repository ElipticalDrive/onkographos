# On-the-fly Gradient Calculation

Also called: Dynamic normal calculation

## Overview
On-the-fly gradient calculation is a technique for computing surface normal vectors during the rendering pass by sampling neighboring volume data, thereby avoiding the storage and transmission of precomputed normal maps [S1]. It solves the problem of excessive memory bandwidth usage when rendering large volume datasets that exceed video memory capacity [S1]. Unlike pre-computed normals, which offer faster rasterization if data fits in VRAM, this method trades increased rasterization cost for eliminated bus transfer costs, making it superior for out-of-core rendering scenarios [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume density field $V(x,y,z)$ and current voxel position $(x,y,z)$ [S1].
*   **Output:** Normal vector $\mathbf{n}$ at $(x,y,z)$ [S1].

**Data Structures:**
*   The volume data is stored as a dense grid or texture [G].
*   No additional normal map structure is allocated [S1].

**Steps:**
1.  **Sample Neighbors:** Retrieve the density values of the six nearest neighbors along the coordinate axes [S1]. Let $V_{i,j,k}$ be the density at the current voxel [G]. The neighbors are defined as $V_{x+} = V_{i+1,j,k}$, $V_{x-} = V_{i-1,j,k}$, $V_{y+} = V_{i,j+1,k}$, $V_{y-} = V_{i,j-1,k}$, $V_{z+} = V_{i,j,k+1}$, and $V_{z-} = V_{i,j,k-1}$ [G].
2.  **Compute Gradient:** Calculate the gradient vector $\nabla V$ using central finite differences [S1]. Assuming uniform voxel spacing $\Delta$, the gradient components are $\nabla V_x = \frac{V_{x+} - V_{x-}}{2\Delta}$, $\nabla V_y = \frac{V_{y+} - V_{y-}}{2\Delta}$, and $\nabla V_z = \frac{V_{z+} - V_{z-}}{2\Delta}$ [G]. The gradient vector is $\mathbf{g} = (\nabla V_x, \nabla V_y, \nabla V_z)$ [G].
3.  **Normalize:** Compute the normal vector $\mathbf{n}$ by normalizing the gradient: $\mathbf{n} = \frac{\mathbf{g}}{\|\mathbf{g}\|}$ [G]. [G] If $\|\mathbf{g}\| < \epsilon$ (e.g., $10^{-6}$), the normal is undefined; return a default vector (e.g., $(0,0,1)$) or handle as a flat surface.
4.  **Lighting:** Use $\mathbf{n}$ in the lighting shader (e.g., Phong or Blinn-Phong model) to compute shading [S1].

**Parameters:**
*   $\Delta$: Voxel spacing. Typically 1.0 if normalized coordinates are used, or the physical voxel size [G].
*   $\epsilon$: Numerical stability threshold. Not given in the sources [G].

**Pitfalls:**
*   **Bandwidth vs. Compute:** Performance can become bandwidth-limited if the volume fits in video memory, as pre-computed normals would be faster [S1].
*   **Boundary Conditions:** The method requires six neighbors [S1]. Voxels on the boundary of the volume lack neighbors [G]. Standard practice is to clamp indices to the nearest valid neighbor or treat boundary voxels as having zero gradient [G].
*   **Precision:** Avoids loss of precision associated with storing normals in limited-bit normal maps (e.g., 8-bit or 16-bit formats) [S1].

## Subtopics

### Multi-resolution Rendering with Finite Difference
This variant applies on-the-fly gradient calculation to neural implicit representations (e.g., Instant-NGP) where automatic differentiation (autograd) is computationally tedious or unsupported for specific patch-based training setups [S2]. Instead of backpropagation, the gradient is obtained by querying the neural model eight additional times in the 3D neighborhood of each point to compute the finite difference gradient [S2]. Due to the huge GPU consumption of high-resolution normal map generation via this method, it is typically restricted to low-resolution outputs (e.g., $100 \times 100$) to reduce computational burden [S2].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel for the calculation, but requires six additional texture queries per sample [S1].
*   **Memory Complexity:** $O(1)$ auxiliary memory per voxel, as no normal map storage is allocated [S1].
*   **Performance:**
    *   **Large Volumes (Out-of-Core):** Superior to pre-computed normals because it eliminates the cost of transferring normal maps across the graphics bus [S1].
    *   **Small Volumes (In-Core):** Inferior to pre-computed normals because the rasterization cost of dynamic calculation exceeds the cost of fetching pre-computed normals from VRAM [S1].
*   **Strengths:** Eliminates bus transfer overhead; avoids precision loss from normal map quantization; reduces memory footprint [S1].
*   **Limitations:** Increases rasterization cost; boundary handling requires care; high GPU consumption in neural variants due to eight additional model queries per point [S1, S2].

## Background
The method was described in the context of hardware-accelerated volume rendering, leveraging newer graphics hardware capabilities to perform sufficient texture lookups in a single pass to derive gradient information [S1]. The multi-resolution variant was introduced to handle gradient computation for Instant-NGP based implementations supporting $128 \times 128$ patches, where autograd was tedious to implement [S2].

## Sources
[S1] Recent advances in hardware-accelerated volume rendering, https://doi.org/10.1016/s0097-8493(03)00146-8, fetched 2026-10-26
[S2] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
