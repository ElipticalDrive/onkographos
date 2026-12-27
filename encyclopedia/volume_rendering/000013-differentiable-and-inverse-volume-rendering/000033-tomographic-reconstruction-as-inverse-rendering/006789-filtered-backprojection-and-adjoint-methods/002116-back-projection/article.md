# Back-projection

Also called: Cone Beam Adjoint, Adjoint Projection, FDK Backprojection, Radon backprojection, Backprojection Kernel, Adjoint Backprojection

## Overview
Back-projection is the adjoint operator $\mathcal{P}^T$ of the forward projection $\mathcal{P}$, used to map 2D projection data (sinograms) back into a 3D volume space [S1, unofficial][S2, unofficial][S3, unofficial]. It serves as the core accumulation step in both analytic reconstruction (e.g., Filtered Back-Projection) and differentiable inverse rendering, where it computes the gradient of the projection loss with respect to the volume estimate [S3, unofficial][S9, unofficial]. Unlike forward projection which integrates along rays, back-projection scatters detector values into volume voxels along the corresponding ray paths [S5, unofficial]. It is distinguished from its sibling [FastFDK](3315-fastfdk.md) by its general definition as the mathematical transpose, whereas FastFDK is a specific optimized approximation for cone-beam geometry [G].

## How it works
**Inputs:**
*   **Projection Data ($p$):** A sinogram array. For spatial-domain parallel beam, shape is $[N_{views}, N_{det}]$ [S1, unofficial]. For Fourier-space methods, shape is $[B, P, H, W/2+1]$ [S2, unofficial]. For cone beam, it includes source/detector geometry [S3, unofficial].
*   **Geometry:** Ray anchors $\mathbf{t}$ and directions $\mathbf{n}$, or source/detector positions and angles [S1, unofficial][S4, unofficial].
*   **Volume Grid:** Defined by origin $\mathbf{x}_0$, spacing $\mathbf{\Delta}$, and dimensions $\mathbf{Q}$ [S4, unofficial].

**Outputs:**
*   **Reconstructed Volume ($x$):** A 3D array (or 2D slice) where voxel values are accumulated from the projection data [S3, unofficial][S5, unofficial].

**Data Structures:**
*   **Ray Spec:** Tuple of $(\mathbf{t}, \mathbf{n})$ where $\mathbf{t} \in \mathbb{R}^D$ is the ray origin and $\mathbf{n} \in \mathbb{R}^D$ is the unit direction vector [S4, unofficial].
*   **Knot Spec:** UniformSpec defining $(\mathbf{x}_0, \mathbf{\Delta}, \mathbf{Q})$ [S4, unofficial].
*   **Stencil:** For interpolation, stores the 8 corner indices $(x_0, y_0, z_0)$ and fractional offsets $(dx, dy, dz)$ of the voxel neighborhood surrounding a ray sample point [S3, unofficial].
*   **Buffer:** A flattened C-ordered array of shape $(Q_1, \dots, Q_D)$ used to accumulate back-projected weights $f_{\mathbf{q}}$ [S4, unofficial].

**Steps:**

1.  **Initialize Volume:** Create an output volume array of zeros with shape matching the grid dimensions [G].
2.  **Iterate Projections:** Loop over each view $i$ and detector pixel $(k, j)$ [S3, unofficial][S7, unofficial].
    *   **Ray Construction:**
        *   *Parallel Beam:* The ray direction is fixed per view angle $\theta_i$ [S1, unofficial].
        *   *Cone Beam:* Calculate source position $\mathbf{s}$ and detector position $\mathbf{d}_{k,j}$ based on geometry parameters (e.g., source distance `scob`, detector distance `scd`) [S7, unofficial]. A ray runs from its view's source to one detector element [S3, unofficial].
    *   **Ray-Volume Intersection:** Determine the entry and exit points of the ray within the volume bounding box [G].
    *   **Sample and Interpolate:**
        *   For each sample point along the ray, compute the fractional voxel coordinates [G].
        *   Identify the 8 neighboring voxels (the stencil) [S3, unofficial].
        *   Compute interpolation weights based on the distance to the voxel corners [G].
        *   For trilinear, weights are $(1-dx)(1-dy)(1-dz)$, etc. [G].
        *   For box splines (order 1 or 2), use the basis function $\psi$ defined by the knot direction vectors $\mathbb{E}$ [S4, unofficial].
    *   **Accumulate (Scatter Add):**
        *   Retrieve the projection value $p_{i,k,j}$ [S3, unofficial].
        *   Distribute $p_{i,k,j}$ to the 8 neighboring voxels (2×2×2 neighborhood) weighted by the interpolation kernel [S3, unofficial].
        *   Use atomic operations (`atomicAdd`) if running in parallel on GPU to handle concurrent writes to the same voxel [S3, unofficial][S7, unofficial].
        *   *Optimization:* Keep pending voxels in registers to minimize atomic contention [S3, unofficial].

**Formulas:**

*   **Cone Beam Geometry (Siddhons):**
    $$ x_1 = \text{scob} \cdot \sin(\theta \cdot i) $$
    $$ y_1 = -\text{scob} \cdot \cos(\theta \cdot i) $$
    $$ z_1 = 51.63 - i \cdot \text{shift} / \text{Npa} $$
    $$ p_1 = (\text{Ndet} / 2.0 - (0.5 + k)) \cdot d $$
    $$ p_3 = z_1 + (\text{Nslice} / 2.0 - (j + 0.5)) \cdot d $$
    $$ x_2 = p_1 \cdot \cos(\theta \cdot i) - p_2 \cdot \sin(\theta \cdot i) $$
    $$ y_2 = p_1 \cdot \sin(\theta \cdot i) + p_2 \cdot \cos(\theta \cdot i) $$
    $$ \text{denom} = y_2 - y_1 $$
    [S7, unofficial]

*   **Fourier Space Backprojection (Central Slice Theorem):**
    Extend 2D Fourier coordinate $\mathbf{k}_{proj} = (k_r, k_c)$ to 3D:
    $$ \mathbf{k}_{3D} = (k_c, k_r, 0) $$
    [S2, unofficial]
    Apply conjugate phase modulation if shifts are present to ensure adjoint relationship:
    $$ \frac{\partial P}{\partial \mathbf{s}} = -i2\pi\mathbf{k}_{proj}P(\mathbf{k}_{proj}) $$
    [S2, unofficial]

*   **Gradient for Optimization:**
    $$ \frac{\partial \mathcal{L}}{\partial x} = \mathcal{P}^T \left( \frac{\partial \mathcal{L}}{\partial \hat{p}} \right) $$
    [G]

**Pseudocode (Cone Beam Adjoint):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def backproject_cone(projections, sources, detectors, volume_shape, n_samples):
    """
    Adjoint of cone beam forward projection.
    projections: list of lists of lists of floats [views, rows, cols]
    sources: list of lists of floats [views, 3]
    detectors: list of lists of lists of floats [views, rows, cols, 3]
    volume_shape: tuple (Z, Y, X)
    n_samples: int
    """
    views, rows, cols = len(projections), len(projections[0]), len(projections[0][0])
    Z, Y, X = volume_shape
    
    # Initialize output volume
    volume = [[[0.0 for _ in range(X)] for _ in range(Y)] for _ in range(Z)]
    
    # Helper: Axis-aligned ray-box intersection
    def ray_box_intersect(ray_o, ray_d, box_min, box_max):
        t_min = float('-inf')
        t_max = float('inf')
        for i in range(3):
            if abs(ray_d[i]) < 1e-6:
                if ray_o[i] < box_min[i] or ray_o[i] > box_max[i]:
                    return False, 0.0, 0.0
            else:
                t1 = (box_min[i] - ray_o[i]) / ray_d[i]
                t2 = (box_max[i] - ray_o[i]) / ray_d[i]
                t_min = max(t_min, min(t1, t2))
                t_max = min(t_max, max(t1, t2))
        if t_max < t_min:
            return False, 0.0, 0.0
        return True, t_min, t_max

    # Helper: Trilinear interpolation weights
    def trilinear_weights(voxel_x, voxel_y, voxel_z):
        ix, iy, iz = int(voxel_x), int(voxel_y), int(voxel_z)
        dx, dy, dz = voxel_x - ix, voxel_y - iy, voxel_z - iz
        w = [
            (1-dx)*(1-dy)*(1-dz), dx*(1-dy)*(1-dz),
            (1-dx)*dy*(1-dz), dx*dy*(1-dz),
            (1-dx)*(1-dy)*dz, dx*(1-dy)*dz,
            (1-dx)*dy*dz, dx*dy*dz
        ]
        return ix, iy, iz, w

    box_min = [0.0, 0.0, 0.0]
    box_max = [float(X), float(Y), float(Z)]

    for v in range(views):
        src = sources[v]
        det_plane = detectors[v]
        
        for r in range(rows):
            for c in range(cols):
                det_pt = det_plane[r][c]
                
                # Ray direction
                ray_dir = [det_pt[i] - src[i] for i in range(3)]
                ray_len = math.sqrt(sum(d*d for d in ray_dir))
                if ray_len < 1e-6:
                    continue
                ray_dir = [d / ray_len for d in ray_dir]
                
                # Ray origin is source
                ray_orig = src
                
                # Ray-BBox intersection
                active, t_min, t_max = ray_box_intersect(ray_orig, ray_dir, box_min, box_max)
                if not active:
                    continue
                    
                # Sample along ray
                step_len = (t_max - t_min) / n_samples
                for s in range(n_samples):
                    t = t_min + (s + 0.5) * step_len
                    sample_pt = [ray_orig[i] + t * ray_dir[i] for i in range(3)]
                    
                    # Map sample_pt to voxel coordinates and compute weights
                    ix, iy, iz, weights = trilinear_weights(sample_pt[0], sample_pt[1], sample_pt[2])
                    
                    # Scatter add projection value to volume
                    # Handles boundary checks implicitly by clamping or skipping if outside
                    if 0 <= ix < X and 0 <= iy < Y and 0 <= iz < Z:
                        volume[iz][iy][ix] += weights[0] * projections[v][r][c]
                        
    return volume
```

**Parameters:**
*   `det_count`: Number of detector pixels. For exact reconstruction of pixels outside the inscribed circle in a 512x512 image, `det_count = ceil(sqrt(2) * 512)` [S1, unofficial].
*   `angles`: Array of sampling angles. For parallel beam, equally spaced in $[0, \pi)$ [S1, unofficial].
*   `order`: Interpolation order (0, 1, or 2). 0 is voxel-based, 1 and 2 correspond to box-spline interpolation orders [S4, unofficial].
*   `sign`: +1 or -1, for adding or subtracting from the volume [S6, unofficial].

## Subtopics

### [Fourier-space Projection Operations](6356-fourier-space-projection-operations.md)
Computes 2D and 3D forward and backward projections by operating directly in the frequency domain using PyTorch's RFFT format. Unlike spatial-domain methods that sample voxel grids, this method transforms reconstruction data to Fourier space, applies rotation and translation via phase modulation, and interpolates non-integer frequency coordinates. It distinguishes itself from spatial back-projection [Back-projection](2450-back-projection.md) and explicit matrix methods [Explicit Radon Matrix Construction](9109-explicit-radon-matrix-construction.md) by offering high performance on CPU, CUDA, and Apple Silicon while supporting end-to-end differentiability for all inputs.

### [Gradient w.r.t Source/Detector Geometry](8258-gradient-w-r-t-source-detector-geometry.md)
Computes the gradient of the forward projection loss with respect to the 3D positions of the X-ray source and the detector panel. It sets itself apart from standard back-projection by providing the adjoint of the geometric perturbation, enabling differentiable tomographic reconstruction where the camera geometry is an optimization variable.

### [Explicit Radon Matrix Construction](9109-explicit-radon-matrix-construction.md)
Explicit Radon Matrix Construction computes the full forward projection matrix $A$ for a parallel-beam CT geometry, mapping voxel values to sinogram bins. It differs from iterative or approximate methods by materializing the complete linear operator, enabling direct algebraic solutions or explicit adjoint verification.

### [Dirac Pixel Kernel](14354-dirac-pixel-kernel.md)
The Dirac Pixel Kernel is a weighting function used in tomographic back-projection that assigns equal importance to all projection lines traversing a pixel, effectively treating the pixel as a binary switch for ray intersection. It is derived directly from the continuous Radon transform equation but does not resolve sampling errors on projections. It is distinguished from sibling kernels like the B-Spline Pixel Kernel by its binary intersection weighting rather than geometric path-length weighting.

### [Cone-beam Backprojection](17464-cone-beam-backprojection.md)
Cone-beam backprojection is an algorithm for the direct reconstruction of a 3D volume model from a set of 2D projections (e.g., X-ray projections) without requiring axial movement of the scanned sample. It differs from parallel-beam methods by accounting for the divergent geometry of the source and detector, effectively "stretching" or interpolating 2D projection images to a focal point in 3D space and accumulating the intersecting volume fractions.

### [Cone-Beam Projection/Backprojection via B-Spline Homographies](18791-cone-beam-projection-backprojection-via-b-spline-homographie.md)
This method performs cone-beam projection and backprojection by decomposing the 3D geometric transform into a sum of 2D homographies (planar projections) and solving for the projection coefficients using B-spline expansions. It addresses the problem of variable magnification in cone-beam tomography, preserving density and handling non-uniform sampling where standard Toeplitz-based constant-magnification methods fail. It differs from [Fourier-space Projection Operations](6356-fourier-space-projection-operations.md) by operating in the spatial domain with explicit B-spline correlations, and from [Cone-beam Backprojection](17464-cone-beam-backprojection.md) by providing a closed-form linear system solution for the resampling coefficients rather than direct interpolation.

### [Backprojection Graph Setup](20991-backprojection-graph-setup.md)
Constructs a processing graph node for backprojection, configuring its parameters from command-line arguments and connecting it to source and sink nodes.

### [Hardware Acceleration (GPU/OpenCL)](21075-hardware-acceleration-gpu-opencl.md)
This family accelerates the back-projection step of tomographic reconstruction by mapping projection weights to volume expansion coefficients on parallel hardware [G]. It distinguishes itself from CPU-based siblings by leveraging GPU compute units (OpenCL) to perform the $O(V \cdot P)$ accumulation of voxel contributions, utilizing either global memory buffers or hardware texture caches for data access [G].

#### Backprojection Kernel (Adjoint Kernel)
A CUDA kernel implementation that distributes sinogram values back into a 3D volume along projection rays, serving as the adjoint operator in the LSQR reconstruction pipeline [S7, unofficial]. It uses `atomicAdd` for scatter operations, which is a bottleneck, and keeps pending voxels in registers to minimize atomic contention [S3, unofficial]. It includes early exits for non-positive sinogram values and near-zero ray denominators to prevent division by zero [S7, unofficial].

#### Integer Backprojection
A strategy to reduce memory traffic congestion by using integer representations (8-bit or 16-bit) for input datasets, allowing more projections to be streamed through the GPU [S11, unofficial]. It performs backprojection operations in 8-bit through the fixed-function pipeline but accumulates in floating-point precision to avoid overflow [S11, unofficial]. Narrowing the dynamic range from 32 to 8 bits results in loss of detail and streak artifacts, especially for low contrast (<0.5%) datasets like the Shepp-Logan phantom, making it sufficient for previewing but not high-precision rendering [S11, unofficial].

## Operating characteristics
*   **Complexity:** Time complexity is $O(N_{views} \cdot N_{det} \cdot N_{samples})$ for the number of ray samples. Memory complexity is $O(V)$ for the volume storage, plus $O(P)$ for the sinogram [S3, unofficial].
*   **Performance:** TorchRadon is up to 125× faster than the Astra Toolbox for Radon forward/backward projections due to GPU utilization and batch operations [S1, unofficial].
*   **Accuracy:** Relative error compared to Astra Toolbox is $8.07 \cdot 10^{-4}$ for forward projection and $4.12 \cdot 10^{-5}$ for backprojection [S1, unofficial].
*   **Limitations:** Unfiltered backprojection creates a blurred image due to low-frequency noise accumulation [S5, unofficial]. FDK yields worse results than iterative methods (like SART) when the number of projections is limited [S10, unofficial].
*   **Hardware:** Highly parallelizable; best suited for GPU acceleration using atomic operations [S3, unofficial][S7, unofficial].

## Background
Back-projection is the inverse process of the Radon transform, reconstructing an image from a sinogram by redistributing data along projection paths [S5, unofficial]. It is a direct method for CT reconstruction, contrasted with iterative methods in terms of memory usage and handling of limited projections [S10, unofficial]. The mathematical adjoint of the 3D→2D forward projection operation accumulates 2D Fourier-space projections into 3D reconstructions [S2, unofficial]. It is a core component of Filtered Back-Projection (FBP), where filtering is applied to emphasize edges and suppress artifacts before or during back-projection [S5, unofficial].

## Sources
[S1] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
[S2] torch-projectors: A High-Performance Differentiable Projection Library for PyTorch, https://doi.org/10.64898/2026.03.10.710885, fetched 2026-10-26 (unofficial)
[S3] itu-biai/torchtomo, https://github.com/itu-biai/torchtomo, fetched 2026-10-27 (unofficial)
[S4] HaouchatY/differentiable_xrt, https://github.com/HaouchatY/differentiable_xrt, fetched 2026-10-27 (unofficial)
[S5] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
[S6] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
[S7] Siddharthpo03/3D-Helical-CT-LSQR-Reconstruction, https://github.com/Siddharthpo03/3D-Helical-CT-LSQR-Reconstruction, fetched 2026-10-27 (unofficial)
[S8] ayush-chauhan-1202/physics-aware-ct-reconstruction, https://github.com/ayush-chauhan-1202/physics-aware-ct-reconstruction, fetched 2026-10-27 (unofficial)
[S9] PDF Differentiable Forward Projector for X-ray Computed Tomography, https://differentiable.xyz/papers-2023/paper_48.pdf, fetched 2026-10-29 (unofficial)
[S10] Space-Time Tomographic Reconstruction of Deforming Objects, https://vccimaging.org/Publications/Zang2020Thesis/Zang2020Thesis.pdf, fetched 2026-10-30 (unofficial)
[S11] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
[S12] ufo-kit/tofu, https://github.com/ufo-kit/tofu, fetched 2026-10-26 (unofficial)
[S13] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
