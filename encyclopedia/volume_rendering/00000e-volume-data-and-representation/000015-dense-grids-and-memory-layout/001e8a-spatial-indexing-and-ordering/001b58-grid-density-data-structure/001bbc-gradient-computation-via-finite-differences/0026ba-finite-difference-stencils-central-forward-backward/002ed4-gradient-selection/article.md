# Gradient Selection

Also called: Finite Difference Stencils, Gradient Mode Selection, Gradient estimation via finite differences

## Overview
Gradient Selection estimates the spatial gradient of a scalar volume field at a specified position by choosing between finite difference schemes based on a runtime configuration parameter [S1, unofficial]. It provides a fixed-grid gradient computation alternative to on-the-fly interpolation methods [G]. The resulting normalized gradient vector substitutes for surface normals in shading models to differentiate between unshaded and shaded volume rendering [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A scalar volume texture $V$, a sampling coordinate $\mathbf{c}$, and a selection mode parameter `gradientMode` [S1, unofficial].
- Output: A normalized gradient vector $\mathbf{g} = \frac{\nabla V}{\|\nabla V\|}$ at $\mathbf{c}$ [S2, unofficial].

**Data Structures:**
- The volume is stored as a 3D texture or grid [G].
- `gradientMode` is an integer uniform or enum controlling the active stencil [S1, unofficial].

**Steps:**
1. **Mode Selection:** Determine the active gradient estimation scheme based on the `gradientMode` parameter [S1, unofficial].
2. **Partial Derivative Computation:** Calculate the partial derivatives $\frac{\partial V}{\partial x}$, $\frac{\partial V}{\partial y}$, and $\frac{\partial V}{\partial z}$ using the selected finite difference stencil [S2, unofficial].
3. **Gradient Assembly:** Construct the gradient vector $\nabla V = (\frac{\partial V}{\partial x}, \frac{\partial V}{\partial y}, \frac{\partial V}{\partial z})$.
4. **Normalization:** Normalize the vector to obtain the surface normal approximation:
   $$ \mathbf{g} = \frac{\nabla V}{\|\nabla V\|} $$
   If $\|\nabla V\| \approx 0$, return a default normal (e.g., $(0,0,1)$) to avoid division by zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_selection(volume, coord, gradient_mode, h=1.0):
    """
    Computes the normalized gradient at coord using the selected mode.
    volume: 3D array or texture object.
    coord: (u, v, w) coordinates.
    gradient_mode: 'CENTRAL' or 'SOBEL'.
    h: voxel spacing.
    """
    if gradient_mode == 'SOBEL':
        grad = gradient_sobel(volume, coord, h)
    else:
        grad = gradient_central(volume, coord, h)
    
    magnitude = (grad[0]**2 + grad[1]**2 + grad[2]**2)**0.5
    if magnitude < 1e-6:
        return (0.0, 0.0, 1.0)
    return (grad[0]/magnitude, grad[1]/magnitude, grad[2]/magnitude)

def gradient_central(volume, coord, h):
    dx = (sample(volume, coord + (0.5*h, 0, 0)) - sample(volume, coord + (-0.5*h, 0, 0))) / h
    dy = (sample(volume, coord + (0, 0.5*h, 0)) - sample(volume, coord + (0, -0.5*h, 0))) / h
    dz = (sample(volume, coord + (0, 0, 0.5*h)) - sample(volume, coord + (0, 0, -0.5*h))) / h
    return (dx, dy, dz)

def gradient_sobel(volume, coord, h):
    gx, gy, gz = 0.0, 0.0, 0.0
    for i in range(-1, 2):
        for j in range(-1, 2):
            for k in range(-1, 2):
                if i == 0 and j == 0 and k == 0:
                    continue
                wx = sobel_weight_x(i, j, k)
                wy = sobel_weight_y(i, j, k)
                wz = sobel_weight_z(i, j, k)
                val = sample(volume, coord + (i*h, j*h, k*h))
                gx += wx * val
                gy += wy * val
                gz += wz * val
    return (gx / h, gy / h, gz / h)

def sobel_weight_x(i, j, k):
    y_w = 1.0 if j == 0 else 2.0
    z_w = 1.0 if k == 0 else 2.0
    x_w = -1.0 if i == -1 else (0.0 if i == 0 else 1.0)
    return x_w * y_w * z_w

def sobel_weight_y(i, j, k):
    x_w = 1.0 if i == 0 else 2.0
    z_w = 1.0 if k == 0 else 2.0
    y_w = -1.0 if j == -1 else (0.0 if j == 0 else 1.0)
    return x_w * y_w * z_w

def sobel_weight_z(i, j, k):
    x_w = 1.0 if i == 0 else 2.0
    y_w = 1.0 if j == 0 else 2.0
    z_w = -1.0 if k == -1 else (0.0 if k == 0 else 1.0)
    return x_w * y_w * z_w

def sample(tex, uv):
    return tex[uv]
```

**Parameters:**
- `gradientMode`: Enum or integer selecting the stencil [S1, unofficial].
- $h$ (voxel spacing): Step size for finite differences [G]. If $h \neq 1$, divide computed derivatives by $h$.

**Edge Cases and Pitfalls:**
- **Noisy Data:** Simple central differences may produce noisy gradients; more complex estimation schemes may be required for noisy data [S2, unofficial].
- **Boundaries:** When stencil neighbors fall outside the volume domain, boundary handling (clamping, zero-padding, or extrapolation) is required [G].
- **Zero Magnitude:** Points with constant scalar values have zero gradient magnitude; normalization must guard against division by zero [G].

## Subtopics

### [Cubic Shading](9681-cubic-shading.md)
Uses all 26 neighbors in a 3x3x3 window for smoother normals. Choose when high-quality shading is needed and performance allows.

### [Gradient Selection — Central/Forward/Backward](12132-gradient-selection-central-forward-backward.md)
Selects scheme based on proximity to boundaries. Choose when boundary accuracy is critical.

## Operating characteristics
- **Time Complexity:** $O(1)$ per voxel, proportional to the number of neighbors in the stencil [G].
- **Memory Complexity:** $O(1)$ auxiliary memory [G].
- **Strengths:** Simple to implement; flexible mode selection [G].
- **Limitations:** Central differences are sensitive to noise [S2, unofficial].
- **When to Use:** When surface normals are needed for shading and the volume data is relatively clean (Central) or requires noise reduction (Sobel) [S2, unofficial].
- **When Not to Use:** When high-order accuracy is required or when hardware acceleration for specific kernels is available [G].

## Background
Gradient estimation is a fundamental step in shaded volume rendering, substituting for surface normals to compute lighting [S2, unofficial]. The method originated with the need to differentiate between unshaded and shaded rendering techniques [S2, unofficial]. The selection between central and Sobel modes is a practical implementation detail found in modern volume rendering libraries and shaders [S1, unofficial].

## Sources
[S1] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S2] PDF Volume Rendering - Isenberg, https://tobias.isenberg.cc/graphics/uploads/Class/07-volume-rendering.pdf, fetched 2026-10-28 (unofficial)
