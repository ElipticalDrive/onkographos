# SPH Voxelization via Kernel Smoothing

Also called: Voxel Grid Rendering (SPH)

## Overview
SPH Voxelization via Kernel Smoothing converts unstructured Smoothed Particle Hydrodynamics (SPH) particle data into a fixed 3D voxel grid by computing the smoothed density and scalar quantities at fixed grid positions [S1]. It solves the SPH interpolation equation directly on a uniform grid, enabling the use of fixed-grid downstream applications such as radiative transfer codes [S1]. Unlike [Grid Interpolation Voxelization](25248-grid-interpolation-voxelization.md), which typically uses simpler interpolation kernels or distance-based weighting, this method strictly adheres to the SPH kernel formalism (specifically the Wendland-C2 kernel) and handles periodic boundary conditions and multi-resolution smoothing lengths inherent to cosmological simulations [S1].

## How it works
**Inputs:**
- Particle dataset containing coordinates, masses, smoothing lengths ($h$), and scalar attributes (e.g., temperature, internal energy) [S1].
- Grid resolution $N$ (side length of the cubic output grid) [S1].
- Simulation box size and boundary conditions (periodic or open) [S1].
- Optional: Rotation matrix and center, spatial region mask, particle subset mask [S1].

**Outputs:**
- A 3D voxel grid (UniformGrid) of shape $(N, N, N)$ containing the smoothed volumetric quantity (e.g., mass density in $M_\odot/\text{Mpc}^3$ or temperature in K) [S1].

**Data Structures:**
- **Particle Array:** Structured array or list of objects with fields: `coordinates` (3D vector), `masses` (scalar), `smoothing_length` (scalar), and attribute fields (e.g., `temperature`) [S1].
- **Voxel Grid:** 3D NumPy array or equivalent dense tensor of shape $(N, N, N)$, initialized to zero [S1].

**Algorithm:**
The method computes the smoothed value $\tilde{A}_i$ for each voxel $i$ by summing contributions from all particles $j$ whose smoothing kernels overlap with the voxel center [S1].

1. **Preprocessing (Smoothing Lengths):**
   If the particle type lacks precomputed smoothing lengths (e.g., dark matter), generate them using `generate_smoothing_lengths` before rendering [S1]. The function requires particle coordinates, box size, and parameters such as `kernel_gamma`, `neighbours`, `speedup_fac`, and `dimension` [S1].

2. **Grid Initialization:**
   Initialize the output voxel grid $V$ of size $N \times N \times N$ to zero [S1].

3. **Particle Iteration & Kernel Scatter:**
   For each particle $j$ with position $\mathbf{x}_j$, mass $m_j$, smoothing length $h_j$, and attribute $A_j$:
   a. Determine the bounding box of the kernel support in grid coordinates [S1].
   b. Identify all voxels $i$ whose centers $\mathbf{x}_i$ lie within distance $2 h_j$ of $\mathbf{x}_j$ [S1].
   c. Compute the kernel weight $W_{ij}$ for each overlapping voxel [S1].
   d. Accumulate the contribution to the voxel grid [S1].

4. **Kernel Evaluation:**
   The smoothed value for each voxel $i$ is computed as $\tilde{A}_i = \sum_j A_j W_{ij, 3D}$, where $j$ represents all particles in the simulation and $W$ is the 3D kernel [S1]. The 3D kernel $W_{ij, 3D}$ is implemented as the product of 1D kernels [G]. The SWIFT implementation uses the Wendland-C2 kernel [S1]. The 1D Wendland-C2 kernel $W(r, h)$ is defined as:
   $$ W(r, h) = \left( 1 - \frac{r}{2h} \right)^4 \left( 2\frac{r}{h} + 1 \right) \quad \text{for } r \le 2h $$
   [G] The exact normalization constant for the 3D kernel is not specified in the sources; standard implementations apply a normalization factor $C$ such that $\int W_{3D} dV = 1$ [G].

5. **Periodic Boundary Handling:**
   If `periodic=True`, for each particle $j$, generate 8 additional periodic copies at offsets $(\pm L_x, \pm L_y, \pm L_z)$, where $L$ is the box size [S1]. Sum contributions from the original particle and all copies that overlap with the grid [S1]. This ensures edge voxels receive full kernel contributions [S1].

6. **Normalization (for non-mass quantities):**
   To obtain volumetric quantities like temperature:
   a. Render the mass field: $M_i = \sum_j m_j W_{ij, 3D}$ [S1].
   b. Render the mass-weighted quantity field: $Q_i = \sum_j (m_j A_j) W_{ij, 3D}$ [S1].
   c. Compute the final quantity: $A_i = Q_i / M_i$ [S1].
   Handle division by zero by setting $A_i = 0$ or a default value where $M_i \approx 0$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def wendland_c2_kernel_1d(r, h):
    """1D Wendland-C2 kernel shape function."""
    q = r / h
    mask = q <= 2.0
    val = np.zeros_like(r)
    val[mask] = (1.0 - 0.5 * q[mask])**4 * (2.0 * q[mask] + 1.0)
    return val

def render_sph_voxel_grid(coordinates, masses, smoothing_lengths, attributes, project, 
                          resolution, box_size, periodic=True, rotation_matrix=None, 
                          rotation_center=None, region=None, mask=None):
    """
    Render SPH particles to a voxel grid using Kernel Smoothing.
    """
    N = resolution
    L = box_size
    dx = L / N
    
    # 1. Apply Rotation if specified
    coords = coordinates.copy()
    if rotation_matrix is not None:
        if rotation_center is None:
            rotation_center = np.array([L/2, L/2, L/2])
        coords = (coords - rotation_center) @ rotation_matrix.T + rotation_center
    
    # 2. Apply Mask
    if mask is not None:
        coords = coords[mask]
        masses = masses[mask]
        h = smoothing_lengths[mask]
        attrs = {k: v[mask] for k, v in attributes.items()}
    else:
        h = smoothing_lengths
        attrs = attributes
        
    # 3. Handle Periodic Copies (8 additional copies per source)
    if periodic:
        offsets = [
            np.array([L, L, L]), np.array([L, L, -L]), np.array([L, -L, L]), np.array([L, -L, -L]),
            np.array([-L, L, L]), np.array([-L, L, -L]), np.array([-L, -L, L]), np.array([-L, -L, -L])
        ]
        all_coords, all_masses, all_h, all_attrs_list = [], [], [], []
        for off in offsets:
            all_coords.append(coords + off)
            all_masses.append(masses)
            all_h.append(h)
            all_attrs_list.append(attrs)
        coords = np.vstack(all_coords)
        masses = np.concatenate(all_masses)
        h = np.concatenate(all_h)
        attrs = {k: np.concatenate([a[k] for a in all_attrs_list]) for k in attrs}
    else:
        attrs = attrs # Keep as dict of arrays
        
    # 4. Initialize Grid
    grid = np.zeros((N, N, N))
    
    # 5. Scatter Particles to Grid
    # Extract attribute to render
    proj_vals = attrs[project]
    
    for i in range(len(coords)):
        xj = coords[i]
        mj = masses[i]
        hj = h[i]
        Aj = proj_vals[i]
        
        # Determine voxel bounds
        R = 2 * hj
        min_idx = max(0, int(np.floor((xj[0] - R) / dx)))
        max_idx = min(N-1, int(np.floor((xj[0] + R) / dx)))
        min_idx_y = max(0, int(np.floor((xj[1] - R) / dx)))
        max_idx_y = min(N-1, int(np.floor((xj[1] + R) / dx)))
        min_idx_z = max(0, int(np.floor((xj[2] - R) / dx)))
        max_idx_z = min(N-1, int(np.floor((xj[2] + R) / dx)))
        
        for ix in range(min_idx, max_idx + 1):
            for iy in range(min_idx_y, max_idx_y + 1):
                for iz in range(min_idx_z, max_idx_z + 1):
                    # Voxel center
                    xi = np.array([ix * dx + dx/2, iy * dx + dx/2, iz * dx + dx/2])
                    
                    # Distance vector
                    diff = xi - xj
                    r = np.linalg.norm(diff)
                    
                    if r < 2 * hj:
                        # Compute Kernel Weight (separable 1D kernels)
                        wx = wendland_c2_kernel_1d(abs(diff[0]), hj)
                        wy = wendland_c2_kernel_1d(abs(diff[1]), hj)
                        wz = wendland_c2_kernel_1d(abs(diff[2]), hj)
                        
                        # 3D Kernel Value (normalization constant omitted per source)
                        W = wx * wy * wz
                        
                        grid[ix, iy, iz] += Aj * W
                        
    return grid
```

**Parameters:**
- `resolution`: Side length of the output cubic grid (e.g., 256, 512, 1024) [S1].
- `project`: Particle attribute to render (e.g., 'masses', 'mass_weighted_temps') [S1].
- `parallel`: Boolean flag to enable parallel processing (e.g., using Numba) [S1].
- `periodic`: Boolean flag for periodic boundary conditions (default True) [S1].
- `backend`: 'scatter' (standard single-resolution) or 'nested' (multi-resolution, faster for wide range of smoothing lengths) [S1].
- `rotation_matrix`: 3x3 matrix for box rotation [S1].
- `rotation_center`: Point for rotation center [S1].
- `region`: Bounding box `[min_x, max_x, min_y, max_y, min_z, max_z]` to restrict rendering [S1].
- `mask`: Boolean array to select a subset of particles [S1].

**Edge Cases and Pitfalls:**
- **Periodic Boundaries:** If `periodic=True`, particles at the edge contribute to voxels on multiple sides. The implementation sums 8 additional periodic copies of each particle [S1]. If a mask is used, only periodic copies of masked particles are included, which may lead to missing contributions if the mask does not include particles on the opposite side of the boundary [S1].
- **Rotation and Periodicity:** Periodic boundary wrapping is incompatible with rotations. If rotating, `periodic` must be set to `False` [S1].
- **Smoothing Lengths:** Particle types without precomputed smoothing lengths (e.g., dark matter) require generation via `generate_smoothing_lengths` before rendering [S1].
- **Division by Zero:** When computing volumetric quantities (e.g., temperature) by dividing mass-weighted fields by mass fields, voxels with zero mass must be handled to avoid NaNs [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources. The 'nested' backend is faster for simulations with a wide range of smoothing lengths (e.g., zoom-in runs) [S1].
- **Memory Complexity:** Not given in the sources.
- **Performance:** The implementation uses Numba optimizations for parallel processing, reducing overhead [S1].
- **Strengths:** Accurate representation of SPH physics; handles periodic boundaries; supports various particle types and attributes [S1].
- **Limitations:** High memory usage for large resolutions; periodic boundary handling with masks can be tricky; rotation and periodicity are mutually exclusive [S1].
- **When to Use:** When downstream applications require fixed-grid data (e.g., radiative transfer) and the input data is SPH particle data [S1].
- **When Not to Use:** When real-time rendering is required and the dataset is too large for the voxel grid; when the simulation does not use SPH kernels [S1].

## Background
This method is part of the SWIFT cosmological simulation code ecosystem, implemented in the `swiftsimio` library [S1]. It is designed to bridge the gap between particle-based SPH simulations and grid-based analysis tools [S1]. The use of the Wendland-C2 kernel aligns with modern SPH formulations that favor compact support kernels for improved stability and accuracy [S1].

## Sources
[S1] Volume Rendering — SWIFTsimIO 12.1.4 documentation, https://swiftsimio.readthedocs.io/en/latest/visualisation/volume_render.html, fetched 2026-11-05
