# Surface Normal Calculation via Central Difference

Also called: Central Difference Normal, Central Difference Normal Estimation, Finite Difference Normal Approximation

## Overview
Calculates the surface normal $\hat{n}$ at an intersection point $P$ within a scalar field by approximating the gradient $\nabla \rho$ using a central difference scheme [S1, unofficial]. It differs from its parent method by explicitly requiring trilinear interpolation calls to evaluate the scalar field at displaced points, rather than relying on pre-computed or stored gradients [S1, unofficial].

## How it works
**Inputs:**
- Intersection point $P = (P_x, P_y, P_z)$ in voxel coordinates [S1, unofficial].
- Scalar field $\rho$ accessible via trilinear interpolation [S1, unofficial].
- Voxel dimensions $dx, dy, dz$ (width of a single voxel in each direction) [S1, unofficial].

**Outputs:**
- Surface normal vector $\hat{n}$ [S1, unofficial].

**Data Structures:**
- The scalar field $\rho$ is accessed via a trilinear interpolation function $\rho(x, y, z)$, which returns the interpolated density value at arbitrary coordinates [S1, unofficial].

**Steps:**
1. Evaluate the scalar field at six points surrounding $P$ to approximate the partial derivatives along each axis [S1, unofficial].
2. Compute the gradient components using the central difference formula:
   $$ \hat{n} \approx \begin{bmatrix} \frac{\rho(P_x + dx) - \rho(P_x - dx)}{2dx} \\ \frac{\rho(P_y + dy) - \rho(P_y - dy)}{2dy} \\ \frac{\rho(P_z + dz) - \rho(P_z - dz)}{2dz} \end{bmatrix} $$
   [S1, unofficial].
3. Normalize the resulting gradient vector to obtain the unit normal $\hat{n}$ [G].

**Parameters:**
- $dx, dy, dz$: The width of a single voxel in the x, y, and z directions respectively [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** If sampling requires data outside the volume bounds, assume the volume data's edge values repeat indefinitely (clamp) [S1, unofficial]. This is typically handled by hardware texture addressing modes such as `cudaAddressModeClamp` [S1, unofficial].
- **Higher Order Accuracy:** A higher-order $O(h^4)$ central difference scheme exists, defined as:
  $$ f'(x) \approx \frac{-f(x + 2h) + 8f(x + h) - 8f(x - h) + f(x - 2h)}{12h} $$
  [S1, unofficial]. This requires 12 trilinear interpolations total [S1, unofficial]. However, it provides only marginal visual improvement over the $O(h^2)$ scheme, noticeable only when zoomed in extremely closely with correct Phong shading parameters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_central_difference_normal(P, voxel_size, sample_field):
    """
    Calculates surface normal using O(h^2) central difference.
    
    Args:
        P: Tuple (Px, Py, Pz) representing the intersection point.
        voxel_size: Tuple (dx, dy, dz) representing voxel dimensions.
        sample_field: Function rho(x, y, z) performing trilinear interpolation with clamp addressing.
        
    Returns:
        Normalized normal vector (nx, ny, nz).
    """
    Px, Py, Pz = P
    dx, dy, dz = voxel_size
    
    # Approximate partial derivatives using central differences
    # sample_field must handle boundary clamping (e.g., cudaAddressModeClamp)
    grad_x = (sample_field(Px + dx, Py, Pz) - sample_field(Px - dx, Py, Pz)) / (2 * dx)
    grad_y = (sample_field(Px, Py + dy, Pz) - sample_field(Px, Py - dy, Pz)) / (2 * dy)
    grad_z = (sample_field(Px, Py, Pz + dz) - sample_field(Px, Py, Pz - dz)) / (2 * dz)
    
    # Normalize the gradient vector to obtain unit normal
    magnitude = math.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    
    if magnitude == 0:
        return (0.0, 0.0, 1.0) # Fallback for degenerate cases [G]
        
    return (grad_x / magnitude, grad_y / magnitude, grad_z / magnitude)
```

## Subtopics

### [Grid Gradient Normal Estimation](14609-grid-gradient-normal-estimation.md)
Computes vertex normals for a mesh by estimating the gradient of the underlying scalar field at grid vertices using finite differences, then interpolating these normals to mesh vertices. It differs from face-normal averaging by sampling the density function directly, which is considered an alternative to averaging face normals for smooth shading if the field is differentiable.

### Normal Estimation from Padded Point Grid
Computes surface normals by taking the cross product of vertical and horizontal difference vectors on a padded point grid, masked by validity checks [S3, unofficial].
1. Compute vertical vector: `vec_vert = points_pad[:, :, :h, k : w + k] - points_pad[:, :, 2 * k : h + (2 * k), k : w + k]` [S3, unofficial].
2. Compute horizontal vector: `vec_hori = points_pad[:, :, k : h + k, :w] - points_pad[:, :, k : h + k, 2 * k : w + (2 * k)]` [S3, unofficial].
3. Compute validity mask by multiplying five valid_pad slices: `valid_mask = valid_pad[:, :, k : h + k, k : w + k] * valid_pad[:, :, :h, k : w + k] * valid_pad[:, :, 2 * k : h + (2 * k), k : w + k] * valid_pad[:, :, k : h + k, :w] * valid_pad[:, :, k : h + k, 2 * k : w + (2 * k)]` [S3, unofficial].
4. Threshold mask: `valid_mask = valid_mask > 0.5` [S3, unofficial].
5. Compute cross product and normalize:
   ```python
   def cross_product_3d(a, b):
       return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

   def normalize_3d(v):
       mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
       if mag == 0: return [0.0, 0.0, 0.0]
       return [x / mag for x in v]

   # For each grid element:
   cross = cross_product_3d(vec_vert, vec_hori)
   normal = normalize_3d([-c for c in cross])
   ```
   [S3, unofficial].
Parameters: $k$: padding offset/stride parameter used for slicing the padded grid [S3, unofficial]. $h, w$: height and width of the target grid [S3, unofficial]. $d_{min}$: minimum depth threshold for validity [S3, unofficial].

## Operating characteristics
- **Complexity:** The standard $O(h^2)$ method requires six calls to trilinear interpolation [S1, unofficial]. The $O(h^4)$ variant requires twelve trilinear interpolations total [S1, unofficial].
- **Performance:** In practice, the overhead of the $O(h^4)$ scheme slowed renderers by only 0–2 FPS on datasets ranging from $32 \times 32 \times 32$ to $1024 \times 768 \times 256$ [S1, unofficial].
- **Strengths:** Simple to implement; leverages existing trilinear interpolation hardware; provides smooth shading for isosurfaces [S1, unofficial].
- **Limitations:** The $O(h^4)$ improvement is visually negligible except at extreme zoom levels with specific Phong parameters, making the $O(h^2)$ scheme generally preferred for performance [S1, unofficial].

## Background
Originated in the work of Yoon, Demers, Kim, and Neumann for the 1997 IEEE Visualization conference paper on accelerating volume visualization by exploiting temporal coherence [S1, unofficial]. The method relies on the calculus principle that the gradient of a scalar field points in the direction of steepest ascent [S1, unofficial].

## Sources
[S1] GPU Accelerated Voxel Traversal using the Prediction Buffer, https://people.cs.vt.edu/yongcao/publication/pdf/Braley10.pdf, fetched 2026-10-25 (unofficial)
[S2] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S3] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)
