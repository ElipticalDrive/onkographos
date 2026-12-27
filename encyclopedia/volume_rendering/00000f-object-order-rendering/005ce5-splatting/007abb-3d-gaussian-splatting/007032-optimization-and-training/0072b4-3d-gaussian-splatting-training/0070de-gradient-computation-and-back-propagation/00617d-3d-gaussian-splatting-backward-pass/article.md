# 3D Gaussian Splatting Backward Pass

Also called: 3DGS backward pass, DiffRasterizer backward pass

## Overview
The 3D Gaussian Splatting backward pass computes gradients of a rendering loss with respect to the learnable parameters of 3D Gaussian primitives (position, covariance, opacity, color, and spherical harmonic coefficients) [S1, unofficial]. It differs from standard rasterization by propagating gradients through the differentiable projection and compositing operations via a dedicated CUDA kernel, enabling end-to-end training of the scene representation [S1, unofficial].

## How it works
The backward pass is implemented as a CUDA kernel encapsulated in a `DiffRasterizer` class that takes forward pass buffers and an upstream loss gradient to compute per-primitive gradients [S1, unofficial].

### Inputs and Outputs
**Inputs:**
* `model_attributes`: Current state of the Gaussian primitives (3D positions, covariances, opacities, SH coefficients, etc.) [S1, unofficial].
* `camera_matrices`: View and projection matrices for the current camera [S1, unofficial].
* `fov_tangents`: Tangent of the half-field-of-view values, identical to those computed in the forward pass [S1, unofficial].
* `forward_buffers`: Results from the forward pass, specifically `radii`, `framebuffer`, `geometry_buffer`, `binning_buffer`, and `image_buffer` [S1, unofficial].
* `loss_gradient`: The gradient of the loss function with respect to the rendered image, shape $(H, W, 3)$ [S1, unofficial].

**Outputs:**
* `d_xyz`: Gradient w.r.t. 3D positions, shape $(n\_points, 3)$ [S1, unofficial].
* `d_mean2D`: Gradient w.r.t. 2D mean positions, shape $(n\_points, 3)$ [S1, unofficial].
* `d_conic`: Gradient w.r.t. the 2D conic matrix (inverse covariance), shape $(n\_points, 2, 2)$ [S1, unofficial].
* `d_color`: Gradient w.r.t. SH features, shape $(n\_points, 3)$ [S1, unofficial].
* `d_opacity`: Gradient w.r.t. opacity, shape $(n\_points, 1)$ [S1, unofficial].
* `d_cov3D`: Gradient w.r.t. 3D covariance parameters, shape $(n\_points, 6)$ [S1, unofficial].
* `d_sh`: Gradient w.r.t. SH coefficients, shape $(n\_points, n\_sh\_feature\_size, 3)$ [S1, unofficial].
* `d_scale`: Gradient w.r.t. scaling factors, shape $(n\_points, 3)$ [S1, unofficial].
* `d_rotation`: Gradient w.r.t. rotation quaternions, shape $(n\_points, 4)$ [S1, unofficial].

### Data Structures
The implementation uses PyTorch tensors on the GPU [G]. Key structures include `DiffRasterizerForwardResult`, which contains `n_rendered` (count of visible primitives), `framebuffer`, `radii`, `geometry_buffer`, `binning_buffer`, and `image_buffer` [S1, unofficial]. The `DiffRasterizerBackwardResult` structure contains the gradient tensors listed above, plus a copy of `radii` [S1, unofficial].

### Algorithm Steps
1. **Initialize Gradient Tensors**: Allocate zero-initialized CUDA tensors for all output gradients (`d_xyz`, `d_mean2D`, `d_conic`, `d_color`, `d_opacity`, `d_cov3D`, `d_sh`, `d_scale`, `d_rotation`) with shapes matching the number of primitives $n\_points$ [S1, unofficial].
2. **Copy Forward Data**: Copy the `radii` from the forward pass result to the backward result structure to ensure consistency [S1, unofficial].
3. **Compute FOV Tangents**: Calculate the tangent of the half-field-of-view values, ensuring they match the forward pass exactly [S1, unofficial].
4. **Invoke CUDA Kernel**: Call the `DiffRasterizer` backward function with model attributes, camera matrices, FOV tangents, forward buffers, loss gradient, and gradient output tensors [S1, unofficial].

### Formulas and Gradients
The backward pass computes gradients for raw parameters by propagating them through the differentiable transformations applied during the forward pass [S1, unofficial]. Opacity is computed via a sigmoid function, scaling factors via an exponential function, and rotation quaternions via normalization [S1, unofficial]. Gradients for the raw parameters are scaled accordingly by the derivatives of these transformations [S1, unofficial]. The 2D conic matrix is the inverse of the projected 2D covariance and is used for efficient Gaussian evaluation [S1, unofficial]. The sources do not provide explicit closed-form derivatives for the conic matrix or spherical harmonic basis functions [S1, unofficial].

### Pseudocode
The following pseudocode represents the high-level logic of the backward pass invocation and tensor management, based on the `gscache` implementation [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def allocate_zeros(shape):
    """Allocates a zero-initialized tensor-like structure."""
    return [0.0] * (shape[0] * shape[1] if len(shape) == 2 else 1)

def copy_tensor(src):
    """Copies tensor data from forward to backward result."""
    return src.copy()

def compute_fov_tangents(fov_x, fov_y):
    """Computes tangent of half-FOV, matching forward pass exactly."""
    return (math.tan(fov_x / 2), math.tan(fov_y / 2))

class DiffRasterizerBackwardResult:
    def __init__(self, radii, d_xyz, d_conic, d_opacity, d_color, d_mean2D, d_cov3D, d_sh, d_scale, d_rotation):
        self.radii = radii
        self.d_xyz = d_xyz
        self.d_conic = d_conic
        self.d_opacity = d_opacity
        self.d_color = d_color
        self.d_mean2D = d_mean2D
        self.d_cov3D = d_cov3D
        self.d_sh = d_sh
        self.d_scale = d_scale
        self.d_rotation = d_rotation

def backward_pass(gaussian_model, camera_matrix, fov_x, fov_y, forward_result, loss_gradient):
    # 1. Allocate zero-initialized gradient tensors
    n_points = gaussian_model.num_primitives
    n_sh_feature_size = (gaussian_model.sh_degree + 1) ** 2
    
    d_xyz = allocate_zeros((n_points, 3))
    d_mean2D = allocate_zeros((n_points, 3))
    d_conic = allocate_zeros((n_points, 2, 2))
    d_color = allocate_zeros((n_points, 3))
    d_opacity = allocate_zeros((n_points, 1))
    d_cov3D = allocate_zeros((n_points, 6))
    d_sh = allocate_zeros((n_points, n_sh_feature_size, 3))
    d_scale = allocate_zeros((n_points, 3))
    d_rotation = allocate_zeros((n_points, 4))
    
    # 2. Copy radii from forward result
    radii_backward = copy_tensor(forward_result.radii)
    
    # 3. Compute FOV tangents (must match forward pass)
    fov_tangents = compute_fov_tangents(fov_x, fov_y)
    
    # 4. Invoke CUDA kernel
    # The sources do not provide the internal CUDA kernel implementation.
    # It iterates over pixels and visible Gaussians to compute gradients.
    # backward_kernel(gaussian_model, camera_matrix, fov_tangents, forward_result, loss_gradient,
    #                 d_xyz, d_mean2D, d_conic, d_color, d_opacity, d_cov3D, d_sh, d_scale, d_rotation)
    
    # 5. Return backward result
    return DiffRasterizerBackwardResult(
        radii=radii_backward,
        d_xyz=d_xyz, d_conic=d_conic, d_opacity=d_opacity, d_color=d_color,
        d_mean2D=d_mean2D, d_cov3D=d_cov3D, d_sh=d_sh, d_scale=d_scale, d_rotation=d_rotation
    )
```

### Edge Cases and Pitfalls
* **Empty Scene**: If `n_points` is 0, the model initializes with a dummy point at $-10^{30}$ to avoid empty tensor issues [S1, unofficial].
* **Normalization**: Rotation quaternions are normalized during the forward pass. The backward pass must account for this normalization when computing gradients w.r.t. raw quaternion parameters [S1, unofficial].
* **Scaling**: Scaling factors are exponentiated during the forward pass. The gradient w.r.t. raw scale is scaled by the exponential of the raw scale [S1, unofficial].
* **Boundary Conditions**: Gaussians outside the frustum are culled in the forward pass [S1, unofficial]. The backward pass only computes gradients for rendered primitives (`n_rendered`), so gradients for culled primitives remain zero [S1, unofficial].

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage conditions are Not given in the sources. [S1, unofficial]

## Background
The 3D Gaussian Splatting backward pass is implemented in the `gscache` repository, an unofficial implementation [S1, unofficial]. It enables the training of 3D Gaussian primitives from 2D images by providing gradients for the rasterization process [S1, unofficial].

## Sources
[S1] DBauer15/gscache, https://github.com/DBauer15/gscache, fetched 2026-10-26 (unofficial)
