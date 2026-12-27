# Size Volume Computation
Also called: Correa and Ma Size Volume, Size Attribute, Tamanho
## Overview
Size Volume Computation generates a tertiary volumetric attribute quantifying the local scale or spatial extent of features for use in multidimensional transfer functions in Direct Volume Rendering (DVR) [S2, unofficial]. It addresses the mathematical difficulty of defining descriptors for size variations, which remains visually intuitive [S1, unofficial].
## How it works
**Inputs and Outputs**
- Input: A volume $V$ [S2, unofficial].
- Optional Input: An intensity range $[I_{min}, I_{max}]$ to restrict scale-space computation to specific features [S2, unofficial].
- Output: A size volume $S$ of the same dimensions as $V$, where each voxel stores the estimated size of the largest feature at that location [S2, unofficial].

**Data Structures**
- Input Volume $V$: 3D array [S2, unofficial].
- Size Volume $S$: 3D array of the same dimensions as $V$ [S2, unofficial].
- Blob List: A list of tuples $(x, y, z, t)$, where $(x, y, z)$ are spatial coordinates and $t$ is the detected scale (size) [S2, unofficial].

**Steps**
1. **Scale-Space Computation**: Create a scale space from $V$ using anisotropic diffusion to improve feature localization [S2, unofficial]. Let $V_0 = V$. For each scale level $i$, apply anisotropic diffusion to $V_{i-1}$ to produce $V_i$ [S2, unofficial]. [G] The specific diffusion coefficient formula is not provided in the sources.
2. **Scale Detection**: Detect blobs as local maxima in both the spatial and scale domains using the classical normalized Laplacian kernel [S2, unofficial]. For each scale level $t$ in the scale space, compute the normalized Laplacian and identify local maxima across the 3D spatial domain and the scale domain [S2, unofficial]. Store detected blobs as tuples $(x, y, z, t)$ in the Blob List [S2, unofficial].
3. **Back Projection**: Map the detected blob sizes back to the voxel grid using Shepard's interpolation with Wendland polynomials [S2, unofficial]. For each voxel $(x_v, y_v, z_v)$, calculate the Euclidean distance $d_b$ to each detected blob center $(x_b, y_b, z_b)$. Compute the weight $w_b$ for each blob using a Wendland polynomial kernel $W(d_b, r)$, where $r$ is a cutoff radius. Aggregate contributions from all blobs. Keep only the largest size value $t$ among contributing blobs at each voxel to mask out smaller features [S2, unofficial].
4. **Intensity Range Filtering**: If an intensity range $[I_{min}, I_{max}]$ is specified, compute the scale space only for voxels within this range to prevent larger features from masking smaller ones in specific intensity bands [S2, unofficial].

**Parameters**
- Scale levels: Not given in the sources.
- Diffusion parameters: Not given in the sources.
- Intensity range $[I_{min}, I_{max}]$: Optional. If specified, the scale space is computed only for voxels within this range, preventing larger features from masking smaller ones in specific intensity bands [S2, unofficial].
- Cutoff radius $r$: Not given in the sources.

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
    dims = (len(V), len(V[0]), len(V[0][0]))
    S = [[[0.0 for _ in range(dims[2])] for _ in range(dims[1])] for _ in range(dims[0])]
    for x_v in range(dims[0]):
        for y_v in range(dims[1]):
            for z_v in range(dims[2]):
                contributing_sizes = []
                for (x_b, y_b, z_b, t_b) in blob_list:
                    d = ((x_v - x_b)**2 + (y_v - y_b)**2 + (z_v - z_b)**2)**0.5
                    if r is None or d < r:
                        # [G] Wendland polynomial weight calculation not provided in sources
                        contributing_sizes.append(t_b)
                if contributing_sizes:
                    S[x_v][y_v][z_v] = max(contributing_sizes)
                else:
                    S[x_v][y_v][z_v] = 0.0
    return S
```
## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Strengths: Provides a physically meaningful attribute for size-based transfer functions, allowing categorization of objects like tumors and vessels [S1, unofficial].
- Limitations: Smaller features may be masked by larger ones without intensity range filtering [S2, unofficial].
- When to use: When size is a critical discriminant for visualization, such as in medical imaging for distinguishing vessel sizes or tumor extents [S1, unofficial].
## Background
The method was adapted by Correa and Ma (2008) for Direct Volume Rendering (DVR) [S1, unofficial]. It is based on ideas from computer vision, where defining mathematical descriptors for size variations is known to be difficult, although visually intuitive [S1, unofficial]. The technique analyzes multiscale fields and pyramid schemes to categorize objects inserted in a volume [S1, unofficial]. It is used in conjunction with other tertiary attributes like occlusion and statistical information for multidimensional transfer function design [S2, unofficial].
## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
