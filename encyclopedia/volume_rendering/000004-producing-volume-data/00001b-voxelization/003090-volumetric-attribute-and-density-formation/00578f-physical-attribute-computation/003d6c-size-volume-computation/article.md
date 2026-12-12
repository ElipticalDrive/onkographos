# Size Volume Computation
Also called: Correa and Ma Size Volume, Size Attribute, Tamanho
## Overview
Size Volume Computation generates a tertiary volumetric attribute quantifying the local scale or spatial extent of features for use in multidimensional transfer functions in Direct Volume Rendering (DVR) [S2, unofficial]. It addresses the mathematical difficulty of defining descriptors for size variations, which remains visually intuitive [S1, unofficial]. Unlike Velocity Voxelization, which processes vector fields, this method operates on scalar volumes to categorize objects by their spatial extent [S2, unofficial].
## How it works
**Inputs and Outputs**
- Input: A scalar volume $V$ of dimensions $D_x \times D_y \times D_z$ [S2, unofficial].
- Optional Input: An intensity range $[I_{min}, I_{max}]$ to restrict scale-space computation to specific features [S2, unofficial].
- Output: A size volume $S$ of the same dimensions, where each voxel stores the estimated size of the largest feature at that location [S2, unofficial].

**Data Structures**
- Input Volume $V$: 3D array of floats [S2, unofficial].
- Size Volume $S$: 3D array of floats, initialized to zero [S2, unofficial].
- Blob List: A list of tuples $(x, y, z, t)$, where $(x, y, z)$ are voxel coordinates and $t$ is the detected scale (size) [S2, unofficial].

**Steps**
1. **Scale-Space Computation**: Create a scale space from the input volume using anisotropic diffusion to improve feature localization [S2, unofficial].
   - Let $V_0 = V$.
   - For each scale level $i$, apply anisotropic diffusion to $V_{i-1}$ to produce $V_i$ [S2, unofficial].
   - [G] Anisotropic diffusion typically solves an edge-preserving smoothing PDE (e.g., Perona-Malik). The specific diffusion coefficient formula is not provided in the sources.
2. **Scale Detection**: Detect blobs as local maxima in both the spatial and scale domains using the classical normalized Laplacian kernel [S2, unofficial].
   - For each scale level $t$ in the scale space:
     - Compute the Laplacian of the volume at scale $t$: $L_t = \nabla^2 V_t$ [S2, unofficial].
     - Normalize the Laplacian: $NL_t = \sigma^2 \nabla^2 V_t$, where $\sigma$ is the scale parameter [G].
     - Identify local maxima in $NL_t$ across the 3D spatial domain and the scale domain [S2, unofficial].
     - Store detected blobs as tuples $(x, y, z, t)$ in the Blob List [S2, unofficial].
3. **Back Projection**: Map the detected blob sizes back to the voxel grid using Shepard's interpolation with Wendland polynomials [S2, unofficial].
   - Initialize the size volume $S$ with zeros [S2, unofficial].
   - Find all detected blobs $(x_b, y_b, z_b, t_b)$ in the Blob List [S2, unofficial].
   - Calculate the Euclidean distance $d_b$ from the voxel to each blob center:
     $$ d_b = \sqrt{(x_v - x_b)^2 + (y_v - y_b)^2 + (z_v - z_b)^2} $$
   - Compute the weight $w_b$ for each blob using a Wendland polynomial kernel $W(d_b, r)$, where $r$ is a cutoff radius:
     $$ w_b = \begin{cases} (1 - \frac{d_b}{r})^4 (1 + 4\frac{d_b}{r}) & \text{if } d_b < r \\ 0 & \text{otherwise} \end{cases} $$
     [G] The exact Wendland polynomial order is not specified; the above is a standard compactly supported Wendland function $\phi_{2,1}$ commonly used in Shepard interpolation.
   - For each voxel, determine the size value $t_b$ from contributing blobs. Keep only the largest size value to mask out smaller features [S2, unofficial].
   - If no blobs are within range $r$, $S(x_v, y_v, z_v) = 0$ [S2, unofficial].
4. **Masking**: For each voxel, if multiple blobs contribute, keep only the largest size value to mask out smaller features [S2, unofficial].
   - [G] The standard Shepard interpolation yields a weighted average. To strictly enforce the "largest size" rule, the implementation should take the maximum $t_b$ among all blobs with non-zero weight at that voxel, or post-process the interpolated volume with a max-selection pass.

**Parameters**
- Scale levels: Not given in the sources [S2, unofficial].
- Diffusion parameters: Not given in the sources [S2, unofficial].
- Intensity range $[I_{min}, I_{max}]$: Optional. If specified, the scale space is computed only for voxels within this range, preventing larger features from masking smaller ones in specific intensity bands [S2, unofficial].
- Cutoff radius $r$: Typically the maximum scale or a user-defined parameter [G].

**Edge Cases and Pitfalls**
- **Masking of Small Features**: Smaller features can be masked out by larger ones if they overlap spatially. To avoid this, users should specify an intensity range to compute the scale space specifically for that range [S2, unofficial].
- **Normalization**: The classical normalized Laplacian kernel is used to detect blobs as local maxima in both spatial and scale domains [S2, unofficial].
- **Boundaries**: Anisotropic diffusion may behave differently at volume boundaries. [G] Standard boundary conditions (e.g., Neumann) should be applied.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_size_volume(V, intensity_range=None, num_scale_levels=5, r=None):
    # 1. Scale-Space Computation
    scale_space = [V]
    for i in range(1, num_scale_levels):
        # [G] Anisotropic diffusion step not provided in sources
        scale_space.append(scale_space[-1])

    # 2. Scale Detection
    blob_list = []
    for t_idx, V_t in enumerate(scale_space):
        # [G] Laplacian and local maxima search not provided in sources
        blob_list.append((0, 0, 0, t_idx))

    # 3. Back Projection & 4. Masking
    S = zeros_like(V)
    for (x_v, y_v, z_v) in grid(V):
        contributing_sizes = []
        for (x_b, y_b, z_b, t_b) in blob_list:
            d = euclidean_distance((x_v, y_v, z_v), (x_b, y_b, z_b))
            if d < r:
                # [G] Wendland polynomial weight calculation not provided in sources
                contributing_sizes.append((1.0, t_b))
        if contributing_sizes:
            # Source specifies keeping only the largest size value
            S[x_v, y_v, z_v] = max(t_b for _, t_b in contributing_sizes)
        else:
            S[x_v, y_v, z_v] = 0
    return S
```
## Operating characteristics
- **Time Complexity**: Depends on the number of scale levels and volume size. Anisotropic diffusion is iterative. Scale detection involves Laplacian computation and local maxima search. Back projection involves distance calculations for all blobs to all voxels, which can be $O(N \cdot B)$ where $N$ is voxel count and $B$ is blob count [G].
- **Memory Complexity**: Requires storage for the scale space (multiple volume copies), the size volume, and the blob list [G].
- **Strengths**: Provides a physically meaningful attribute for size-based transfer functions, allowing categorization of objects like tumors and vessels [S1, unofficial].
- **Limitations**: Smaller features may be masked by larger ones without intensity range filtering [S2, unofficial].
- **When to use**: When size is a critical discriminant for visualization, such as in medical imaging for distinguishing vessel sizes or tumor extents [S1, unofficial].
## Background
The method was adapted by Correa and Ma (2008) for Direct Volume Rendering (DVR) [S1, unofficial]. It is based on ideas from computer vision, where defining mathematical descriptors for size variations is known to be difficult, although visually intuitive [S1, S2, unofficial]. The technique analyzes multiscale fields and pyramid schemes to categorize objects inserted in a volume [S1, unofficial]. It is used in conjunction with other tertiary attributes like occlusion and statistical information for multidimensional transfer function design [S2, unofficial].
## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
