# Scaling and Rotation Matrix Construction

Also called: SRT matrix

## Overview
Constructs a $3 \times 3$ transformation matrix $L$ by combining per-dimension scaling factors $s$ with a rotation matrix $R$ derived from a quaternion $r$ [S1, S2, S3, S4, unofficial]. It applies anisotropic scaling and orientation to 3D primitives in a single linear operation [G]. It differs from [Scaling Matrix Construction](4126-scaling-matrix-construction.md) by incorporating rotation, and from [Transformation Matrix Construction](12879-transformation-matrix-construction.md) by excluding translation [G].

## How it works
**Inputs:**
- `s`: Scaling factors. Shape $(N, 3)$ where $N$ is the batch size [S1, S2, S3, S4, unofficial]. $s_i = [s_{i,0}, s_{i,1}, s_{i,2}]$ [G].
- `r`: Rotation quaternions. Shape $(N, 4)$ [S1, S2, S3, S4, unofficial]. Format is typically $[w, x, y, z]$ or $[x, y, z, w]$; the implementation must match the convention used in `build_rotation` [G].

**Outputs:**
- `L`: Transformation matrix. Shape $(N, 3, 3)$ [S1, S2, S3, S4, unofficial].

**Data Structures:**
- `L`: A tensor of shape $(N, 3, 3)$ initialized to zeros [S1, S2, S3, S4, unofficial].
- `R`: A rotation matrix of shape $(N, 3, 3)$ computed from `r` [S1, S2, S3, S4, unofficial].

**Steps:**
1. Initialize `L` as a zero tensor of shape $(N, 3, 3)$ [S1, S2, S3, S4, unofficial].
2. Construct the diagonal scaling matrix components [S4, unofficial]. For each primitive $i$, set the diagonal elements:
   $$ L_{i,0,0} = s_{i,0} $$
   $$ L_{i,1,1} = s_{i,1} $$
   $$ L_{i,2,2} = s_{i,2} $$
   [S1, S2, S3, S4, unofficial]
3. Compute the rotation matrix $R$ from the quaternion $r$ using a helper function `build_rotation(r)` [S1, S2, S3, S4, unofficial].
4. Compute the final transformation matrix by multiplying the scaling matrix $L$ by the rotation matrix $R$:
   $$ L_{\text{final}} = L \times R $$
   [S2, S4, unofficial]. Sources disagree on multiplication order: [S1, unofficial] specifies $L = R \cdot \text{diag}(s)$, while [S2, S4, unofficial] specify $L \cdot R$ [S1, S2, S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def build_scaling_rotation(s: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """
    Constructs a 3x3 transformation matrix L by combining scaling factors s 
    and rotation matrix R derived from quaternion r.
    
    Args:
        s: Scaling factors, shape (N, 3).
        r: Rotation quaternions, shape (N, 4).
        
    Returns:
        L: Transformation matrix, shape (N, 3, 3).
    """
    # Initialize L as zero tensor of shape (N, 3, 3)
    L = torch.zeros(s.shape[0], 3, 3, device=s.device, dtype=s.dtype)
    
    # Set diagonal elements of L to scaling factors
    L[:, 0, 0] = s[:, 0]
    L[:, 1, 1] = s[:, 1]
    L[:, 2, 2] = s[:, 2]
    
    # Compute rotation matrix R from quaternion r
    # Implementation of build_rotation is standard knowledge [G]
    R = build_rotation(r)
    
    # Multiply scaling matrix L by rotation matrix R
    L = torch.bmm(L, R)
    
    return L

def build_rotation(r: torch.Tensor) -> torch.Tensor:
    """
    Helper function to convert quaternion to rotation matrix.
    Standard implementation for wxyz quaternion convention [G].
    """
    # Normalize the quaternion to ensure it is a unit quaternion
    r = r / r.norm(p=2, dim=1, keepdim=True)
    
    w, x, y, z = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    
    N = r.shape[0]
    R = torch.zeros(N, 3, 3, device=r.device, dtype=r.dtype)
    
    # Compute rotation matrix elements
    # Row 0
    R[:, 0, 0] = 1 - 2 * (y**2 + z**2)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    
    # Row 1
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x**2 + z**2)
    R[:, 1, 2] = 2 * (y * z - w * x)
    
    # Row 2
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x**2 + y**2)
    
    return R
```

**Edge Cases and Pitfalls:**
- **Quaternion Convention:** The `build_rotation` function must match the quaternion format (wxyz vs xyzw) used in `r` [G].
- **Non-Unit Quaternions:** Quaternions should be normalized before conversion to rotation matrix to avoid scaling artifacts [G].
- **Zero Scaling:** If any scaling factor is zero, the matrix becomes singular [G].

## Subtopics

### [Transformation Matrix Construction](12879-transformation-matrix-construction.md)
Computes a $4 \times 4$ homogeneous transformation matrix from translation, rotation (Euler angles), and scale factors for 3D geometry. It combines scaling and rotation (from [Scaling and Rotation Matrix Construction](7986-scaling-and-rotation-matrix-construction.md)) with translation to produce a complete model-space transform.

## Operating characteristics
- **Time Complexity:** $O(N)$ for scaling matrix construction and $O(N)$ for rotation matrix construction, where $N$ is the batch size [G]. Matrix multiplication is $O(N \cdot 3^3) = O(N)$ [G].
- **Memory Complexity:** $O(N)$ for storing the output matrix $L$ [G].
- **Performance:** Efficiently vectorized using tensor operations (e.g., PyTorch `torch.bmm`) [G]. Suitable for real-time rendering with large numbers of primitives [G].
- **Strengths:** Combines scaling and rotation in a single step, reducing overhead [G].
- **Limitations:** Does not include translation [G]. Requires a valid quaternion representation [G].

## Background
This method is used in 3D Gaussian Splatting implementations to define the shape and orientation of Gaussian primitives [G]. It is a core component of the rendering pipeline, allowing for efficient transformation of Gaussians from local to world space [G]. The method is implemented in various open-source projects such as MonoGS, InstantSplat, FastGS, and 4D-Gaussian-Splatting [S1, S2, S3, S4, unofficial].

## Sources
[S1] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)
[S2] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S3] fastgs/FastGS, https://github.com/fastgs/FastGS, fetched 2026-10-27 (unofficial)
[S4] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
