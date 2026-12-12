# Deferred Shading for Isosurfaces

Also called: Curvature Estimation, Deferred Shading with Differential Properties, Differential Surface Properties Computation, Gradient and Hessian Estimation, Image-Space Shading

## Overview
Deferred Shading for Isosurfaces is a multi-pass image-space technique that decouples surface property computation from lighting evaluation to render high-quality isosurfaces from scalar volumes [S1]. It solves the problem of efficiently computing complex differential properties (normals, curvatures) for shading without incurring grid-size-dependent costs, by computing these properties in separate rendering passes and applying lighting only to visible pixels in a final pass [S1]. It sets itself apart from direct volume rendering by operating on the reconstructed surface geometry rather than integrating opacity along rays, and from object-space methods by performing all differential calculations in image space using the intersection position derived from the parent method Isosurface and first-hit ray casting [G]. The method operates on the intersection point $\mathbf{p}$ found by the parent method [G]. It computes surface attributes at $\mathbf{p}$ and applies a shading model [G].

## How it works
The pipeline consists of five distinct rendering passes, each writing specific differential properties to off-screen floating-point pixel buffers (textures) [S1].

### Inputs and Outputs
*   **Input**: Scalar volume data $f(\mathbf{x})$ and intersection position image $\mathbf{pos}$ (output of the Ray-Casting pass) [S1].
*   **Output**: Final shaded image. Intermediate outputs include gradient image $\mathbf{g}$, Hessian image $\mathbf{H}$, and curvature images ($\kappa_1, \kappa_2, \mathbf{e}_1, \mathbf{e}_2$) [S1].

### Data Structures
*   **Position Image ($\mathbf{pos}$)**: Stores the 3D world coordinates of the isosurface intersection for each pixel [S1].
*   **Gradient Image ($\mathbf{g}$)**: Stores the volume gradient $\nabla f$ [S1].
*   **Hessian Image ($\mathbf{H}$)**: Stores the second partial derivatives. Due to symmetry, only six unique components are stored [S1].
*   **Curvature Images**: Store principal curvature magnitudes ($\kappa_1, \kappa_2$) and directions ($\mathbf{e}_1, \mathbf{e}_2$) [S1].

### Numbered Steps
1.  **Ray-Casting Pass**: Compute the intersection position $\mathbf{p}$ of the ray with the isosurface $f(\mathbf{x}) = c$ (where $c$ is the threshold) [S1].
2.  **Gradient Pass**: Compute the gradient $\mathbf{g} = \nabla f(\mathbf{p})$ in three rendering passes (one per component $g_x, g_y, g_z$) [S1]. For each component, evaluate a tri-cubic B-spline convolution sum [S1].
3.  **Hessian Pass**: Compute the Hessian matrix $\mathbf{H} = \nabla \mathbf{g}$ in six rendering passes (one for each unique second partial derivative: $f_{xx}, f_{xy}, f_{xz}, f_{yy}, f_{yz}, f_{zz}$) [S1].
4.  **Curvature Pass**: Compute principal curvature magnitudes $\kappa_1, \kappa_2$ and directions $\mathbf{e}_1, \mathbf{e}_2$ in a single rendering pass using $\mathbf{g}$ and $\mathbf{H}$ [S1].
    *   Compute the shape operator $\mathbf{S}$ in the tangent basis:
        $$ \mathbf{S} = \mathbf{P}^T \frac{\mathbf{H}}{|\mathbf{g}|} \mathbf{P} $$
        where $\mathbf{P} = \mathbf{I} - \frac{\mathbf{g}\mathbf{g}^T}{|\mathbf{g}|^2}$ is the projection matrix onto the tangent plane [S1].
    *   Let $\mathbf{A}$ be the $2 \times 2$ matrix representation of $\mathbf{S}$ in the tangent basis [S1]. Compute eigenvalues:
        $$ \kappa_{1,2} = \frac{1}{2} \left( \text{trace}(\mathbf{A}) \pm \sqrt{\text{trace}(\mathbf{A})^2 - 4 \det(\mathbf{A})} \right) $$
    *   Compute eigenvectors (curvature directions) $\mathbf{e}_i$ in the tangent basis using auxiliary vectors $\mathbf{u}, \mathbf{v}$:
        $$ \mathbf{e}_i = \kappa_i \mathbf{u} + (\kappa_i + a_{22} - a_{11}) \mathbf{v} $$
        where $a_{11}, a_{22}$ are diagonal elements of $\mathbf{A}$ [S1].
5.  **Shading Pass**: Render the final image using $\mathbf{pos}, \mathbf{g}, \kappa_{1,2}, \mathbf{e}_{1,2}$ [S1].
    *   Compute surface normal $\mathbf{n} = \mathbf{g} / |\mathbf{g}|$ [S1].
    *   Apply lighting model (e.g., Blinn-Phong) using $\mathbf{n}$ [S1].
    *   Optionally apply curvature-based effects (color mapping, flow advection, NPR) [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
EPSILON = 1e-6

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def length(v): return sqrt(dot(v, v))
def normalize(v): return [x/length(v) for x in v]
def vec_mul(M, v): return [dot(M[i], v) for i in range(3)]
def mat_mul(A, B): return [[dot(A[i], B[j]) for j in range(3)] for i in range(3)]
def trace(M): return M[0][0] + M[1][1]
def determinant2x2(M): return M[0][0]*M[1][1] - M[0][1]*M[1][0]

def compute_tangent_basis(g):
    if abs(g[0]) < 0.9:
        u = normalize([1, 0, 0] - dot([1, 0, 0], g)*g)
    else:
        u = normalize([0, 1, 0] - dot([0, 1, 0], g)*g)
    v = normalize(cross(g, u))
    return u, v

def reconstruct_hessian(h1, h2):
    # h1=(f_xx, f_xy, f_xz), h2=(f_yy, f_yz, f_zz)
    return [[h1[0], h1[1], h1[2]], [h1[1], h2[0], h2[1]], [h1[2], h2[1], h2[2]]]

# Pass 1: Ray-Casting
def pass_ray_casting(volume, ray_origin, ray_direction):
    # Parent method computes intersection p such that f(p) = threshold
    return p

# Pass 2: Gradient
def pass_gradient_component(volume, pos, uv, component_index):
    p = pos[uv]
    # Evaluate tri-cubic B-spline derivative for component_index
    # Requires 8 fetches from volume texture, 3 from 1D weight textures [S1]
    return derivative

# Pass 3: Hessian
def pass_hessian_component(volume, pos, uv, component_pair):
    p = pos[uv]
    # Evaluate second derivative using tri-cubic filtering
    # Requires 11 or 14 texture fetches [S1]
    return second_derivative

# Pass 4: Curvature
def pass_curvature(grad_image, hess_img1, hess_img2, uv):
    g = grad_image[uv]
    H = reconstruct_hessian(hess_img1[uv], hess_img2[uv])
    
    norm_g = length(g)
    if norm_g < EPSILON:
        return 0.0, 0.0, [0,0,0], [0,0,0]
        
    # Projection matrix P onto tangent plane: P = I - gg^T/|g|^2
    P = [[1,0,0],[0,1,0],[0,0,1]]
    for i in range(3):
        for j in range(3):
            P[i][j] -= (g[i]*g[j]) / (norm_g * norm_g)
            
    # Shape operator S = P * (H / |g|) * P
    H_scaled = [[H[i][j]/norm_g for j in range(3)] for i in range(3)]
    S = mat_mul(P, mat_mul(H_scaled, P))
    
    u, v = compute_tangent_basis(g)
    
    # Project S into tangent basis (2x2 matrix A)
    A = [[0,0],[0,0]]
    A[0][0] = dot(u, vec_mul(S, u))
    A[0][1] = dot(u, vec_mul(S, v))
    A[1][0] = dot(v, vec_mul(S, u))
    A[1][1] = dot(v, vec_mul(S, v))
    
    # Eigenvalues (Principal Curvatures)
    tr = trace(A)
    det = determinant2x2(A)
    disc = tr * tr - 4 * det
    if disc < 0: disc = 0
    sqrt_disc = sqrt(disc)
    k1 = 0.5 * (tr + sqrt_disc)
    k2 = 0.5 * (tr - sqrt_disc)
    
    # Eigenvectors (Curvature Directions) in tangent basis
    # e_i = k_i * u + (k_i + A[1][1] - A[0][0]) * v
    e1 = [u[i]*k1 + v[i]*(k1 + A[1][1] - A[0][0]) for i in range(3)]
    e2 = [u[i]*k2 + v[i]*(k2 + A[1][1] - A[0][0]) for i in range(3)]
    
    return k1, k2, normalize(e1), normalize(e2)

# Pass 5: Shading
def pass_shading(pos_image, grad_image, k1, k2, e1, e2, light_positions, light_colors):
    p = pos_image[uv]
    g = grad_image[uv]
    n = normalize(g)
    
    color = [0, 0, 0]
    for light in light_positions:
        l = normalize(light - p)
        v = normalize([-p[0], -p[1], -p[2]]) # View direction
        h = normalize(l + v)
        
        diff = max(dot(n, l), 0.0)
        spec = pow(max(dot(n, h), 0.0), 32.0)
        
        color = [color[i] + light_colors[i]*(diff + spec) for i in range(3)]
        
    return color
```

### Parameters and Typical Values
*   **Tri-cubic B-spline**: Used for gradient and Hessian computation. Requires 8 volume texture fetches + 3 1D weight fetches per gradient component [S1].
*   **Floating-point targets**: Used for intermediate images to preserve precision for differential properties [S1].
*   **Lighting Model**: Standard Blinn-Phong is implemented as a baseline [S1].

### Edge Cases and Pitfalls
*   **Flow Advection Seams**: Advecting flow along curvature directions may produce visible seams because the orientation of curvature direction vectors is not uniquely defined [S1].
*   **Zero Gradient**: If $|\mathbf{g}| \approx 0$, the normal and shape operator are undefined. A guard is required [G].
*   **Precision**: Floating-point images are necessary to store differential properties without quantization artifacts [S1].

## Subtopics

### [Surface shading for thresholded volumes](1159-surface-shading-for-thresholded-volumes.md)
Surface shading for thresholded volumes is a technique where only the surfaces of structures are reconstructed and rendered, distinct from volume rendering which uses all voxel data. It solves the problem of visualizing the shape of segmented structures (such as bones or organs) by treating the object as having a uniform surface color where shading indicates light source location, offering faster rendering speeds because only surface vertices need manipulation rather than every voxel in the volume. It sets itself apart from direct volume rendering by applying shading functions only after the thresholded opaque volume has been determined, rather than integrating opacity along the ray.

### [Normal-based Contextual Shading](6617-normal-based-contextual-shading.md)
Normal-based Contextual Shading is an object-space shading technique applied to isosurfaces to estimate surface normals based on the local pattern of surface voxels, providing superior visual quality compared to image-space depth-gradient shading. It sets itself apart from its parent [Deferred Shading for Isosurfaces](867-deferred-shading-for-isosurfaces.md) by using a discrete, lookup-table-based approach derived from cuberille topology rather than continuous gradient or Hessian computations.

### Deferred Shading for Volume Rendering
A rendering pipeline used in conjunction with raycasting-based rasterization of elliptical splats [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: Image-space complexity, independent of grid size [S1]. The total number of passes is 14 (3 for ray-casting, 3 for gradient, 6 for Hessian, 1 for curvature, 1 for shading) [S1].
*   **Memory Complexity**: Requires storage for multiple floating-point images (position, gradient, Hessian, curvature) [S1].
*   **Performance**: Achieves real-time rates on modern GPUs (e.g., NVIDIA GeForce 6800, GTX 1080 Ti) [S1][S2, unofficial].
*   **Strengths**: High-quality shading with accurate normals and curvatures; decoupled shading allows for complex effects (NPR, flow advection) without re-sampling the volume [S1].
*   **Limitations**: Multiple rendering passes increase overhead; flow advection may exhibit seams [S1].

## Background
The method was introduced in "Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces" by [S1]. It builds on tri-cubic B-spline filtering for accurate derivative estimation [S1].

## Sources
[S1] Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S2] sebastianlipponer/surface_splatting, https://github.com/sebastianlipponer/surface_splatting, fetched 2026-10-28 (unofficial)
