# 3D Gaussian Data Layout

Also called: 3DGS Parameter Storage, Gaussian Struct Definition, GaussianModel, GaussianModel PyTorch Module, GaussianPoint Data Structure

## Overview
The 3D Gaussian Data Layout defines the memory organization and field types for storing per-primitive attributes (position, scale, rotation, opacity, and spherical harmonics coefficients) within a 3D Gaussian Splatting system [S2, unofficial]. It sets itself apart from [Gaussian Data Packing](3257-gaussian-data-packing.md) by defining the logical structure and type conversions (e.g., log-space scaling, quaternion normalization) required before serialization, and from [GeometryState Allocation](5166-geometrystate-allocation.md) by handling parameter representation rather than buffer reservation [S1, S4, unofficial].

## How it works
The layout specifies how raw input data is transformed into the internal representation used by the Gaussian model [S1, S4, unofficial]. Different implementations vary in their choice of storage (Structure-of-Arrays vs. Array-of-Structures) and parameterization (log-space vs. linear space) [S1, S2, S4, unofficial].

### Inputs and Outputs
*   **Input**: Raw Gaussian parameters, typically derived from a point cloud (e.g., COLMAP) or a learned embedding [S1, S3, S4, unofficial]. Includes 3D position, color (stored as spherical harmonics coefficients), scale factors, rotation (quaternion), and opacity [S2, S4, unofficial].
*   **Output**: A structured set of tensors or structs containing normalized, clipped, or transformed parameters ready for rendering [S1, S4, unofficial].

### Data Structures
The layout is implemented differently across frameworks [S1, S2, S4, unofficial].
1.  **PyTorch Module Layout (SoA)**: Used in [S4, unofficial]. Stores parameters as contiguous tensors on the device [S4, unofficial].
    *   `_xyz`: `torch.Tensor` of shape `(N, 3)`, dtype `float32`. Stores 3D positions [S4, unofficial].
    *   `_features_dc`: `torch.Tensor` of shape `(N, 1, 3)`, dtype `float32`. Stores 0th-degree spherical harmonics coefficients (base color) [S2, S4, unofficial].
    *   `_scaling`: `torch.Tensor` of shape `(N, 3)`, dtype `float32`. Stores log-space scaling factors [S4, unofficial].
    *   `_rotation`: `torch.Tensor` of shape `(N, 4)`, dtype `float32`. Stores quaternions $(w, x, y, z)$ [S4, unofficial].
    *   `_opacity`: `torch.Tensor` of shape `(N, 1)`, dtype `float32`. Stores log-odds values for opacity [S4, unofficial].
2.  **Rust Struct Layout (AoS)**: Used in [S2, unofficial]. Defines a single struct per Gaussian [S2, unofficial].
    *   `position`: `na::Vector3<f32>` (x, y, z) [S2, unofficial].
    *   `scale`: `na::Vector3<f32>` (scale_0, scale_1, scale_2) [S2, unofficial].
    *   `opacity`: `f32` [S2, unofficial].
    *   `rotation`: `na::Quaternion<f32>` (w, x, y, z) [S2, unofficial].
    *   `sh`: `na::SVector<f32, 48>`. Stores spherical harmonics coefficients, typically including 3 DC coefficients and 45 higher-order coefficients (Degree 3) [S2, unofficial].
    *   `cov3d`: `na::Matrix3<f32>`. Precomputed 3x3 symmetric covariance matrix [S2, unofficial].
3.  **Python Dataclass Layout**: Used in [S1, unofficial].
    *   `position`: `np.ndarray` shape `(3,)`, `float32` [S1, unofficial].
    *   `color`: `np.ndarray` shape `(3,)`, `float32` [S1, unofficial].
    *   `scale`: `np.ndarray` shape `(3,)`, `float32` [S1, unofficial].
    *   `opacity`: `float`, clipped to $[0.0, 1.0]$ [S1, unofficial].
    *   `rotation`: `np.ndarray` shape `(4,)`, `float32`, default `[1.0, 0.0, 0.0, 0.0]` [S1, unofficial].
    *   `sh_coeffs`: Optional array for higher-order SH [S1, unofficial].

### Initialization and Transformation Steps
The layout requires specific transformations during initialization (`__post_init__` or constructor) to ensure numerical stability and valid physical constraints [S1, S4, unofficial].
1.  **Position**: Convert to `float32` array [S1, S4, unofficial].
2.  **Scale**: If stored in log-space (e.g., `_scaling` in [S4, unofficial]), the linear scale $s$ is retrieved via $s = \min(\exp(s_{\text{log}}), 10.0)$ [S4, unofficial].
3.  **Rotation**: If `None`, initialize to identity quaternion $q = [1.0, 0.0, 0.0, 0.0]$ [S1, unofficial]. Normalize the quaternion to unit length: $q_{\text{norm}} = q / \|q\|$ [S4, unofficial]. Store as `float32` array of shape `(4,)` or `(N, 4)` [S1, S4, unofficial].
4.  **Opacity**: If stored as log-odds (e.g., `_opacity` in [S4, unofficial]), convert to probability $o \in [0, 1]$ via $o = \sigma(o_{\text{log}}) = 1 / (1 + \exp(-o_{\text{log}}))$ [S4, unofficial]. If stored as linear opacity, clip to $[0.0, 1.0]$ [S1, unofficial].
5.  **Spherical Harmonics (SH)**: Degree 0 (DC) is stored as RGB color [S2, S4, unofficial]. In [S4, unofficial], shape is `(N, 1, 3)`. In [S2, unofficial], it is part of the 48-element vector. Higher degrees are stored in `feat_extra` or `sh` vector [S3, unofficial]. The number of coefficients depends on the maximum SH degree $D$, with total coefficients $C = 3(D+1)^2$ [S2, unofficial]. For $D=3$, $C=48$ [S2, unofficial].

### Pseudocode
The following Python-like pseudocode implements the initialization and accessors for the PyTorch-style SoA layout described in [S4, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

class GaussianDataLayout:
    """
    Manages the memory layout and parameter access for 3D Gaussians.
    Implements the SoA layout: _xyz, _features_dc, _scaling, _rotation, _opacity.
    """
    def __init__(self, xyz: torch.Tensor, rgb: torch.Tensor, 
                 scales: torch.Tensor, rots: torch.Tensor, 
                 opacities: torch.Tensor):
        """
        Initialize Gaussian data layout.
        
        Args:
            xyz: (N, 3) float tensor, positions.
            rgb: (N, 3) float tensor, initial 0th-degree SH (color).
            scales: (N, 3) float tensor, initial linear scales.
            rots: (N, 4) float tensor, initial quaternions.
            opacities: (N, 1) float tensor, initial linear opacities [0, 1].
        """
        self._xyz = xyz.float()
        self._features_dc = rgb.float().unsqueeze(1)
        # Store scales in log-space for optimization stability
        self._scaling = torch.log(scales.float())
        # Normalize rotations to unit quaternions
        self._rotation = F.normalize(rots.float(), dim=1)
        # Store opacities in log-odds space for optimization
        # Clip to [eps, 1-eps] before log-odds conversion to prevent singularities [G]
        eps = 1e-6
        self._opacity = torch.log(torch.clamp(opacities.float(), min=eps, max=1 - eps))

    def get_xyz(self) -> torch.Tensor:
        """Return positions (N, 3)."""
        return self._xyz

    def get_scaling(self) -> torch.Tensor:
        """
        Return linear scales (N, 3).
        Converts log-space storage to linear space with upper bound 10.0 [S4, unofficial].
        """
        return torch.clamp(torch.exp(self._scaling), max=10.0)

    def get_rotation(self) -> torch.Tensor:
        """
        Return normalized quaternions (N, 4).
        Ensures unit length [S4, unofficial].
        """
        return F.normalize(self._rotation, dim=1)

    def get_opacity(self) -> torch.Tensor:
        """
        Return linear opacities (N, 1) in [0, 1].
        Converts log-odds storage to probability space [S4, unofficial].
        """
        return torch.sigmoid(self._opacity)

    def get_features_dc(self) -> torch.Tensor:
        """Return 0th-degree SH coefficients (N, 1, 3)."""
        return self._features_dc

    def get_features_rest(self) -> torch.Tensor:
        """Return higher-degree SH coefficients if present."""
        # Not given in the sources for this specific module layout.
        return torch.empty(0)

    def to_device(self, device: torch.device):
        """Move all parameters to the specified device."""
        self._xyz = self._xyz.to(device)
        self._features_dc = self._features_dc.to(device)
        self._scaling = self._scaling.to(device)
        self._rotation = self._rotation.to(device)
        self._opacity = self._opacity.to(device)
```

### Edge Cases and Pitfalls
*   **SH Dimension**: The number of SH coefficients must match the expected dimension for the renderer. Degree 0 requires 3 coefficients. Degree 1 requires 12. Degree 3 requires 48 [S2, unofficial].
*   **Log-odds Precision**: Converting linear opacity to log-odds requires clamping away from exact 0 and 1 to prevent numerical singularities during gradient computation [G].

## Subtopics

### [Gaussian Data Structure](2273-gaussian-data-structure.md)
Primary in-memory container organizing per-primitive attributes into contiguous, batched buffers for efficient GPU access and optimization. Uses Structure-of-Arrays (SoA) to separate attributes, improving memory coalescing during rasterization and simplifying dynamic buffer management during densification and pruning. Choose when optimizing for GPU throughput and dynamic primitive counts.

### [Gaussian Data Packing](3257-gaussian-data-packing.md)
Serializes 3D Gaussian Splatting primitives into a contiguous array of 32-bit unsigned integers for GPU consumption. Stores position, scale, rotation, color, and precomputed covariance in a fixed interleaved layout. Choose when transferring data to fixed-function rasterizers or when memory bandwidth is constrained.

### [GeometryState Allocation](5166-geometrystate-allocation.md)
Reserves and initializes contiguous device memory buffers for the rasterizer to process $P$ Gaussian primitives. Solves dynamic memory management by querying required sizes, allocating a single 128-byte aligned chunk, and initializing field pointers. Choose when managing intermediate rendering states and avoiding per-frame allocation overhead.

## Operating characteristics
*   **Memory**: The SoA layout (PyTorch) stores $N$ Gaussians with $3 + 3 + 3 + 4 + 1 = 14$ floats per Gaussian for the core parameters, plus additional space for SH coefficients [S4, unofficial]. For Degree 3, this is $14 + 48 = 62$ floats per Gaussian [S2, unofficial].
*   **Performance**: Not given in the sources.
*   **Strengths**: Efficient for GPU parallel processing; separates optimization variables (log-space) from rendering variables (linear-space) [S4, unofficial].
*   **Limitations**: Requires careful handling of parameter conversions (log/exp, sigmoid) which adds computational overhead during access [S4, unofficial].
*   **Scaling**: Memory and compute scale linearly with primitive count $N$ [S4, unofficial].

## Background
The layout evolved from early 3D Gaussian Splatting implementations that stored per-primitive parameters for differentiable rendering [S4, unofficial]. It utilizes log-space for scaling and opacity, and quaternion normalization to ensure stable gradient-based optimization [S4, unofficial]. The specific use of log-odds for opacity and log-space for scaling is standard in these implementations [S4, unofficial].

## Sources
[S1] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S2] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S3] cilix-ai/gs-embedding, https://github.com/cilix-ai/gs-embedding, fetched 2026-10-27 (unofficial)
[S4] metin-yat/mini-splat, https://github.com/metin-yat/mini-splat, fetched 2026-10-28 (unofficial)
