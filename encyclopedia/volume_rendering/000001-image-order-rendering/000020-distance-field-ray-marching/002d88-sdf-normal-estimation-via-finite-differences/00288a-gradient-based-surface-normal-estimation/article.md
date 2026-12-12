# Gradient-Based Surface Normal Estimation

Also called: Gradient-based normal estimation, Gradient Normal Estimation, Finite Difference Normals Approximation

## Overview
Gradient-Based Surface Normal Estimation computes the surface normal at a query point by evaluating the spatial gradient of a scalar field and normalizing the resulting vector [S1, S2, S3, unofficial]. It solves the problem of deriving shading information for volume-rendered scenes without storing explicit normal vectors in memory, relying instead on on-the-fly finite difference approximations [S1, S3, unofficial]. Unlike methods that rely on pre-computed normal maps or analytic derivatives of complex implicit surfaces, this approach samples adjacent values in the field to form a local gradient, making it particularly suited for voxelized or texture-based representations where analytic derivatives are unavailable or expensive [S1, unofficial]. It differs from its sibling [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md) by being the foundational technique upon which that parent is built, specifically focusing on the general gradient computation mechanism rather than the specific application to SDF ray marching offsets [G].

## How it works
**Inputs:** A scalar field function $F(p)$ returning a value for a 3D position $p$, a query point $p$, and a step size $\epsilon$ [S2, S5, unofficial].
**Outputs:** A normalized 3D vector $N$ representing the surface normal at $p$ [S2, S3, unofficial].
**Data Structures:** The scalar field is typically stored as a 3D texture or voxel grid [S2, unofficial]. If pre-computed for a volume, a 1D array of unsigned char stores the normal texture with interleaved RGB components [S2, unofficial]. The layout uses index $3 \times (v \times \text{width} + u) + c$ for $c \in \{0, 1, 2\}$ [S2, unofficial]. The format is `GL_RGB` with `GL_UNSIGNED_BYTE` [S2, unofficial].
**Parameters:** $\epsilon$ is the step size for finite difference approximation [S5, unofficial]. For SDF brick mode with smooth normals, $\epsilon$ is calculated as $\text{exp2f}(-n_{\text{octree\_levels}}) \times \frac{1}{m_{\text{sdf.brick\_res}}-1}$ to use one voxel as the radius [S5, unofficial]. A fixed epsilon of $0.0001f$ has been used in implementations, though this may cause precision loss if not aligned with sampling frequency [S3, unofficial]. For density-based estimation, a kernel of size $2^3$ is often used [S1, unofficial].

**Steps:**
1. Evaluate the field at positive offsets $p + (\epsilon, 0, 0)$, $p + (0, \epsilon, 0)$, and $p + (0, 0, \epsilon)$ [S5, unofficial].
2. Evaluate the field at negative offsets $p - (\epsilon, 0, 0)$, $p - (0, \epsilon, 0)$, and $p - (0, 0, \epsilon)$ [S5, unofficial].
3. Compute gradient components using central finite differences: $G_x = \frac{d_x^+ - d_x^-}{2\epsilon}$, $G_y = \frac{d_y^+ - d_y^-}{2\epsilon}$, $G_z = \frac{d_z^+ - d_z^-}{2\epsilon}$ [S2, S5, unofficial]. For discrete voxel grids with unit spacing, this simplifies to $G_x = \frac{V(x+1, y, z) - V(x-1, y, z)}{2}$ [S2, unofficial].
4. Normalize the gradient vector to obtain the normal: $N_x = -\frac{G_x}{\sqrt{G_x^2 + G_y^2 + G_z^2}}$, $N_y = -\frac{G_y}{\sqrt{G_x^2 + G_y^2 + G_z^2}}$, $N_z = -\frac{G_z}{\sqrt{G_x^2 + G_y^2 + G_z^2}}$ [S2, S3, unofficial]. The negative sign accounts for the gradient pointing inward for SDFs while normals point outward [S2, unofficial].
5. Encode the normal components from $[-1, 1]$ to $[0, 255]$ for storage: $C_R = 255 \cdot (N_x + 1) \cdot 0.5$, $C_G = 255 \cdot (N_y + 1) \cdot 0.5$, $C_B = 255 \cdot (N_z + 1) \cdot 0.5$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def magnitude(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

def estimate_gradient_normal(field, p, epsilon):
    """Estimates the surface normal at point p using central finite differences."""
    # Evaluate field at positive offsets
    dx_pos = field(p.x + epsilon, p.y, p.z)
    dy_pos = field(p.x, p.y + epsilon, p.z)
    dz_pos = field(p.x, p.y, p.z + epsilon)
    
    # Evaluate field at negative offsets
    dx_neg = field(p.x - epsilon, p.y, p.z)
    dy_neg = field(p.x, p.y - epsilon, p.z)
    dz_neg = field(p.x, p.y, p.z - epsilon)
    
    # Compute gradient components (central difference)
    gx = (dx_pos - dx_neg) / (2.0 * epsilon)
    gy = (dy_pos - dy_neg) / (2.0 * epsilon)
    gz = (dz_pos - dz_neg) / (2.0 * epsilon)
    
    # Compute magnitude
    mag = math.sqrt(gx*gx + gy*gy + gz*gz)
    
    # Handle zero magnitude to avoid division by zero
    if mag < 1e-8:
        return Vec3(0.0, 0.0, 0.0)
        
    # Normalize and invert (gradient points inward for SDF, normal points outward)
    nx = -gx / mag
    ny = -gy / mag
    nz = -gz / mag
    
    return Vec3(nx, ny, nz)
```

**Edge Cases and Pitfalls:** Boundary voxels request out-of-bounds neighbors, and clamping coordinates replicates boundary values, causing gradient inaccuracies at edges [S2, unofficial]. Zero gradient magnitude in constant regions causes division by zero in normalization, producing NaN/Inf normals if unchecked [S2, unofficial]. A fixed epsilon that is too small relative to the volume sampling frequency can cause precision loss or aliasing [S3, unofficial]. On older hardware like DX10, large lookup textures for integer coordinates may not fit in memory, requiring bitwise arithmetic or breaking integers into smaller parts, which increases lookup counts [S1, unofficial].

## Subtopics

### [SDF Bevel Generation](4312-sdf-bevel-generation.md)
SDF Bevel Generation estimates 3D surface normals for lighting by sampling a Signed Distance Function (SDF) height field at four cardinal offsets, computing finite differences, and applying bevel shaping parameters. It differs from standard gradient estimation by introducing explicit control over edge rounding and thickness, making it suitable for stylized or physically plausible beveled geometry in ray marching. It builds on [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md) [G].

### [Surface Normal Computation from MDF](9299-surface-normal-computation-from-mdf.md)
Computes the surface normal at a query point $p$ by evaluating the gradient of the Modulated Distance Field (MDF) function $d(p, v)$ with respect to position $p$, where $v$ is the associated closest point on the surface or medial axis. It differs from standard Signed Distance Field (SDF) normal estimation by operating on a directed, modulated field that encodes visibility and orientation information, allowing normals to be derived directly from the field's spatial derivatives without explicit mesh reconstruction.

### [2D Gradient Estimation for Shading](10739-2d-gradient-estimation-for-shading.md)
2D Gradient Estimation for Shading computes surface normal vectors from a rendered depth image or a batch of 3D point clouds arranged in a grid using central finite differences on adjacent grid points. It solves the problem of deriving shading information for volume-rendered scenes without recomputing the volume integration or ray marching, allowing for post-processing illumination. Unlike sibling methods that compute normals during the rendering pass, such as [SDF Bevel Generation](4312-sdf-bevel-generation.md) or [Surface Normal Computation from MDF](9299-surface-normal-computation-from-mdf.md), this method operates on the final 2D depth buffer as a lightweight, image-order technique. Its primary limitation is that it may blur sharp features across disjoint object boundaries when depth values represent separate regions in the volume.

### [Gradient-Based Diffuse Shading](12428-gradient-based-diffuse-shading.md)
Gradient-Based Diffuse Shading computes approximate lighting on voxelized surfaces by estimating surface normals dynamically during the rendering pass, rather than pre-computing them during data structure construction. It solves the memory overhead of storing explicit normal vectors in volume data by deriving them from the spatial gradient of the surface position. Unlike methods that rely on pre-computed normal maps or analytic derivatives of signed distance fields, this approach samples adjacent pixels in screen space to form a local triangle, making it particularly suited for image-order rendering of binary or thresholded voxel data.

### SDF Normal Estimation via Backpropagation
Estimates mesh vertex normals by computing the negative gradient of the occupancy output with respect to the vertex positions [S7, unofficial]. The process involves converting vertices to a PyTorch tensor with gradients enabled, passing them through a neural network model to get occupancy logits, summing the output, and calling backward to compute the gradient [S7, unofficial]. The normal is extracted as the negative gradient, normalized [S7, unofficial].

### Specular Highlight via Gradient Normal
Computes specular highlights by finding the volume surface intersection, estimating the surface normal via finite differences of the volume texture, and applying a Blinn-Phong shading model [S8, unofficial]. The ray marches to find the surface intersection, then computes the normal $N$ using central finite differences on the volume texture at the intersection point, normalizes $N$, and calculates the specular intensity using the halfway vector [S8, unofficial].

## Operating characteristics
Time complexity is $O(1)$ per query, requiring 6 field evaluations and basic arithmetic operations [G]. Memory complexity is $O(1)$ auxiliary memory if computed on the fly, or $O(N)$ for a pre-computed normal texture where $N$ is the number of voxels/texels [G, S2]. Measured performance in a particle system collision response context with a $512^3$ voxelgrid shows timings of 0.32 ms for $256^2$ particles, 1.0 ms for $512^2$, and 4.0 ms for $1024^2$ [S1, unofficial]. Strengths include not relying on mesh normals, using voxelized surface normals for high resolution and coherence, and being memory efficient because normals are not stored explicitly [S1, unofficial]. It is accurate even if an arbitrary number of fragments fall in a single voxel [S1, unofficial]. Limitations include potential precision loss or aliasing if epsilon is not chosen carefully [S3, unofficial], boundary effects causing inaccuracies [S2, unofficial], and zero gradients in constant regions requiring handling [S2, unofficial]. It is suitable when only limited distance information is needed or when explicit normal storage is too expensive [S1, unofficial]. It is not suitable when high-frequency detail exceeds the resolution of the field sampling, or when the field is not smooth enough for finite differences to converge [G].

## Background
The method originates from work on single-pass GPU solid voxelization, where density fields resembling distance fields are used to derive normals on the fly [S1, unofficial]. It was presented in "Single-pass GPU Solid Voxelization and Applications", which demonstrated its efficiency for particle systems and collision detection [S1, unofficial]. The technique has since been adapted for various volume rendering contexts, including differentiable volumetric rendering [S7, unofficial] and WebGL volumetric rendering [S8, unofficial].

## Sources
[S1] Single-pass GPU Solid Voxelization and Applications, https://inria.hal.science/inria-00345291, fetched 2026-10-26 (unofficial)
[S2] JINKEJIN/CGprject-VolumeRendering, https://github.com/JINKEJIN/CGprject-VolumeRendering, fetched 2026-10-26 (unofficial)
[S3] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
[S4] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S5] jaeyeol816/Dynamic-NGPs, https://github.com/jaeyeol816/Dynamic-NGPs, fetched 2026-10-27 (unofficial)
[S6] 2JacT/Marching-Cubes-Terrain, https://github.com/2JacT/Marching-Cubes-Terrain, fetched 2026-10-27 (unofficial)
[S7] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S8] rbaravalle/webgl-volumetric, https://github.com/rbaravalle/webgl-volumetric, fetched 2026-10-27 (unofficial)
