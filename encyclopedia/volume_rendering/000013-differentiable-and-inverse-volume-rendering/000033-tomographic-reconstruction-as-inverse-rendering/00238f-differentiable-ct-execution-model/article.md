# Differentiable CT Execution Model

Also called: Differentiable CT Operators, cell-constant ray integrator, diffct, diffct 2.2.1 API, diffct Differentiable CT Execution Model, diffct Native Projector/Backprojector, matched discrete adjoint, native forward model

## Overview
The Differentiable CT Execution Model (implemented as `diffct`) is a PyTorch-based framework for differentiable computed tomography that integrates a cell-constant attenuation field along rays defined by arbitrary per-view acquisition geometry [S1, unofficial]. It solves the forward projection and matched discrete adjoint (backprojection) operations required for gradient-based tomographic reconstruction [S1, unofficial]. It sets itself apart from analytical methods like [Filtered Backprojection and Adjoint Methods](19895-filtered-backprojection-and-adjoint-methods.md) by supporting first-order geometry and surface derivatives for arbitrary trajectories, and from discrete algebraic methods by providing a native, differentiable forward model that maintains numerical parity with its adjoint [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume tensor $x$ of shape $(D, H, W)$ representing the attenuation coefficient field, and a trajectory definition specifying source and detector positions for each view [S1, unofficial].
*   **Output:** A sinogram tensor $y$ of shape $(N_{views}, U, V)$ representing the integrated line integrals (projections), and gradients $\frac{\partial \mathcal{L}}{\partial x}$ and $\frac{\partial \mathcal{L}}{\partial \text{geometry}}$ during backpropagation [S1, unofficial].

**Data Structures and Layout:**
*   **Volume:** Centered on the origin. On an axis with $N$ cells and isotropic spacing $s$, voxel $i$ has center $(i + 0.5 - N/2)s$ and faces at $(i - N/2)s$ and $(i + 1 - N/2)s$ [S1, unofficial].
*   **Detector:** Flat detector sampling uses a half-cell-centered convention. For detector dimensions $U$ and $V$, and spacing $\Delta u, \Delta v$:
    $$ u_k = \left( k - \frac{U-1}{2} \right) \Delta u, \quad v_\ell = \left( \ell - \frac{V-1}{2} \right) \Delta v $$
    where $k \in [0, U-1]$ and $\ell \in [0, V-1]$ [S1, unofficial].
*   **Coordinate Systems:** World coordinates are $(x, y, z)$ [S1, unofficial]. Image arrays use $(H, W)$ corresponding to $(y, x)$ [S1, unofficial]. Volume arrays use $(D, H, W)$ corresponding to $(z, y, x)$ [S1, unofficial].
*   **Beam Types:**
    *   **Parallel:** Stores $(d_n, o_n, e_{u,n})$ where $d_n$ is the unit ray direction orthogonal to the unit detector axis $e_{u,n}$ [S1, unofficial].
    *   **Fan/Cone:** Stores source position $S_n$, isocenter $C_n$, and detector axes $e_{u,n}$ (and $e_{v,n}$ for cone) [S1, unofficial].

**Numbered Steps:**

1.  **Construction:** Initialize `Projector(trajectory, volume_shape, detector_shape, ...)` [S1, unofficial]. The constructor records shapes, pitches, beam type, and execution choices [S1, unofficial]. If geometry has no trainable components, it is cloned [S1, unofficial]. If any trajectory component requires gradients, the geometry is read live on each call, and values needed for backward are saved [S1, unofficial]. Trainable components must be marked before construction [S1, unofficial].
2.  **Forward Projection (`project(x)`):**
    *   For each view $n$, define the ray line equation [S1, unofficial]. For parallel beams:
        $$ r_{n,k}(t) = o_n + u_k e_{u,n} + t d_n $$
        For cone/fan beams, the detector point is $D_{n,k,l} = C_n + u_k e_{u,n} + v_l e_{v,n}$, and the ray direction is $\hat{d} = (D_{n,k,l} - S_n) / \| D_{n,k,l} - S_n \|$ [S1, unofficial].
    *   Use Siddon's grid-plane traversal to clip the ray segment to the volume box [S1, unofficial].
    *   Integrate the cell-constant attenuation field $f(r)$ along the clipped ray segment:
        $$ p(n, k, l) = \int_{t_{start}}^{t_{end}} f(r_{n,k,l}(t)) \, dt $$
    *   Return the sinogram $y$ [S1, unofficial].
3.  **Backprojection (`backproject(y)`):**
    *   Compute the matched discrete adjoint of the forward projection [S1, unofficial].
    *   Map the measurement residuals (gradients from the loss) from the sinogram space back into the volume space using the same ray traversal logic, ensuring the gradient flow $\frac{\partial \mathcal{L}}{\partial x} = \mathcal{P}^T \left( \frac{\partial \mathcal{L}}{\partial \hat{p}} \right)$ is consistent with the forward operator [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
from diffct import Projector, circular_trajectory_3d, fdk

# 1. Define Trajectory
trajectory = circular_trajectory_3d(
    num_views=360,
    sid=320.0,
    sdd=512.0,
    device="cpu"
)

# 2. Initialize Projector
A = Projector(
    trajectory=trajectory,
    volume_shape=(128, 128, 128),
    detector_shape=(192, 128),
    beam="cone",
    detector_spacing=1.0
)

# 3. Prepare Volume
x = torch.ones(A.volume_shape, device="cuda", requires_grad=True)

# 4. Forward Projection
y = A.project(x)

# 5. Backprojection (Adjoint)
adjoint = A.backproject(y)

# 6. Analytical Reconstruction (Optional)
angles = torch.arange(360, device="cuda") * (2 * math.pi / 360)
reconstruction = fdk(
    sinogram=y,
    trajectory=trajectory,
    volume_shape=A.volume_shape,
    angles=angles,
    detector_spacing=1.0,
    isocenter=(0, 0, 0)
)
```

**Edge Cases and Pitfalls:**
*   **Ray Clipping:** The ray segment is clipped to the volume box [S1, unofficial]. Rays do not extend through the detector or behind the source [S1, unofficial]. Source and detector-pixel coincidences are invalid [S1, unofficial].
*   **Edge-on Detector:** The native flat path rejects detectors viewed edge-on from the source [S1, unofficial].
*   **Float32 Stability:** For stable float32 setup, at least one source or detector-center endpoint must lie within $10^6$ voxel lengths of the volume center, and both must lie within $10^{15}$ [S1, unofficial]. Sampled divergent surfaces apply corresponding checks; positions must remain finite in float32 [S1, unofficial].
*   **Differentiability Limits:** Cell-constant point-ray sampling does not integrate a pixel footprint and is only piecewise differentiable in geometry [S1, unofficial]. Voxel spacing is constrained to be isotropic [S1, unofficial].
*   **Analytical Restrictions:** Analytical FBP/FDK rejects trainable acquisition geometry and isocenter, returning incomplete derivatives [S1, unofficial]. Native path supports first-order trajectory/surface derivatives and first-order image/sinogram derivatives [S1, unofficial].

## Subtopics

### Attenuation-based Rendering
A rendering equation adapted for X-ray tomography where intensity is attenuated along the ray path, rather than emitted/reflected [S2, unofficial]. It assumes symmetry along the ray (reversing bounds does not change intensity) [S2, unofficial]. It conceptually fixes the sample at the origin and rotates the camera around the origin [S2, unofficial]. The rendered intensity is $I = I_0 \exp(-\int \mu(s) ds)$, where $I_0$ is source intensity and $\mu(s)$ is the density/attenuation coefficient [S2, unofficial]. It adds a trainable flat field background to account for non-saturated detector response [S2, unofficial].

### [Differential Rendering for CT Reconstruction](6462-differential-rendering-for-ct-reconstruction.md)
An inverse rendering technique that reconstructs volumetric absorption coefficients from 2D X-ray projections by optimizing scene parameters via gradient descent. It minimizes the Mean Squared Error (MSE) between differentially rendered images and reference projections. Unlike traditional algebraic reconstruction techniques, it relies on fully auto-differentiable rendering engines to compute gradients directly from the rendering equation. It sets itself apart by utilizing a specific multi-view iterative rotation strategy with fixed 45° steps and ADAM optimization.

### [DiffVox](10071-diffvox.md)
A self-supervised framework for Cone-Beam Computed Tomography (CBCT) reconstruction that directly optimizes a discrete voxel grid representation using physics-based differentiable X-ray rendering. It solves the sparse-view reconstruction problem by parameterizing the unknown volume as a voxel grid and using differentiable forward models (Siddon's method or trilinear interpolation) to render 2D projections. Unlike traditional iterative methods that suffer from sparse-view artifacts or neural field approaches that are computationally prohibitive, DiffVox achieves high-quality reconstructions with significantly faster runtimes.

### [Shape from Projections via Differentiable Forward Projector](13333-shape-from-projections-via-differentiable-forward-projector.md)
This method estimates 3D shapes represented by a triangular mesh directly from tomographic projection data. It treats tomographic reconstruction as a rendering process, extending a differentiable rasterizer to optimize the 3D geometry.

### [Volume Reconstruction via Linear System Inversion](14421-volume-reconstruction-via-linear-system-inversion.md)
This method inverts the volume rendering process to optimize volume properties (emission, albedo, extinction) such that the rendered output matches user-defined target images. It sets itself apart by formulating the inverse problem as a linear system $o = Wa$ solved in the least-squares sense, relying on local support basis functions for computational efficiency. Unlike gradient-based optimization, this method directly computes coefficients via matrix inversion or least-squares solvers.

### [Basic GPU D2VR Framework](16533-basic-gpu-d2vr-framework.md)
A method for GPU-accelerated Direct Volume Rendering (D2VR) that reconstructs a 3D volume from 2D projections distributed around a circular orbit. It specifically enables the reconstruction of image-aligned volume slices in front-to-back order, a structural requirement that facilitates occlusion culling and empty space skipping during rendering. It differs from general GPU ray casting by explicitly managing the geometric relationship between projection sets and viewing vectors to maintain slice alignment for acceleration techniques.

### [Joint Reconstruction and Motion Compensation via Differentiable Projector](19400-joint-reconstruction-and-motion-compensation-via-differentia.md)
This method solves the problem of motion artifacts in Cone-Beam Computed Tomography (CBCT) by jointly estimating the attenuation volume and rigid motion parameters within a single optimization loop. Unlike sibling methods that rely on gradient-free stochastic optimization or computationally expensive volume warping via differentiable interpolation, this approach uses a differentiable forward projector to compute analytical gradients for both the image and motion parameters. It sets itself apart by optimizing a projection-domain data fidelity objective directly, avoiding the need for image-based sharpness criteria or repeated large-volume transformations.

## Operating characteristics
*   **Time and Memory Complexity:** Native operations return float32 data on the input device [S1, unofficial]. Memory partitioning modes include view partitions (replicate volume state) and spatial partitions (distribute volume state but replicate ray batches) [S1, unofficial]. Tensor streaming bounds CUDA residency without removing full host tensors or autograd state [S1, unofficial].
*   **Measured Performance:** Cross-node view partitioning demonstrated checked numerical parity and up to 6.74× projection speedup on eight GPUs in a $512^3$ experiment [S1, unofficial].
*   **Strengths:** Supports arbitrary trajectories, non-circular orbits, and parameterized detector surfaces [S1, unofficial]. Provides matched discrete adjoint for stable gradient-based optimization [S1, unofficial]. Supports distributed execution across multiple GPUs and CPU/disk storage [S1, unofficial].
*   **Limitations:** Cell-constant point-ray sampling does not integrate a pixel footprint [S1, unofficial]. Voxel spacing must be isotropic [S1, unofficial]. Analytical FBP/FDK is approximate away from circular settings and rejects trainable geometry [S1, unofficial]. Automatic planning cannot guarantee allocation under arbitrary fragmentation [S1, unofficial].
*   **When to Use:** When differentiable geometry calibration or arbitrary trajectory optimization is required within a PyTorch pipeline [S1, unofficial]. When distributed reconstruction across multiple GPUs is needed [S1, unofficial].
*   **When Not to Use:** When pixel footprint integration is critical (use separable footprints if available in older versions, though not exposed in 2.x) [S1, unofficial]. When analytical reconstruction with trainable geometry is required (use native path instead) [S1, unofficial].

## Background
The Differentiable CT Execution Model (`diffct`) was developed by Yipeng Sun, Linda-Sophie Schneider, Chengze Ye, and Andreas Maier at the Pattern Recognition Lab, Friedrich-Alexander University Erlangen-Nürnberg [S1, unofficial]. It implements computed-tomography projection and reconstruction in PyTorch using Numba CUDA kernels [S1, unofficial]. The framework supports parallel, fan, and cone beams, non-circular trajectories, and parameterized detector surfaces [S1, unofficial]. It is used in PyTorch for differentiable programming, geometry calibration, and distributed reconstruction on CUDA GPUs [S1, unofficial].

## Sources
[S1] diffct: Differentiable CT Operators from Circular Orbits to Arbitrary Trajectories, https://doi.org/10.20944/preprints202605.1446.v2, fetched 2026-10-26 (unofficial)
[S2] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
