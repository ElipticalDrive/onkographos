# Gradient Selection

Also called: Finite Difference Stencils, Gradient Mode Selection, Gradient estimation via finite differences

## Overview
Gradient Selection is a runtime strategy that chooses between Central Difference and Sobel gradient estimation based on a `gradientMode` uniform [S1, unofficial]. It solves the problem of estimating the normalized gradient vector of a scalar field to substitute for surface normals in volume shading models [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A scalar volume texture $T$, a sampling coordinate $\mathbf{c}$, and a mode selector $M$ (e.g., `gradientMode`) [S1, unofficial].
- Output: A normalized gradient vector $\mathbf{g}_{norm}$ [S2, unofficial].

**Data Structures:**
- The volume is stored as a 3D texture or grid [G].
- The mode selector $M$ is an integer or enum: $M = \text{GRADIENT\_SOBEL}$ or equivalent for Central Difference [S1, unofficial].

**Steps:**
1. Evaluate the mode selector $M$ [S1, unofficial].
2. If $M$ indicates Sobel mode, compute the gradient using the Sobel operator [S1, unofficial].
3. Otherwise, compute the gradient using Central Difference [S1, unofficial].
4. Normalize the resulting vector to use as a surface normal [S2, unofficial].

**Formulas:**
For Central Difference (isotropic grid spacing $h$):
The central difference approximation for the gradient components uses isotropic grid spacing $h$ [G].
$$ \mathbf{g}_{central} = \left[ \frac{T(\mathbf{c} + h\hat{x}) - T(\mathbf{c} - h\hat{x})}{2h}, \frac{T(\mathbf{c} + h\hat{y}) - T(\mathbf{c} - h\hat{y})}{2h}, \frac{T(\mathbf{c} + h\hat{z}) - T(\mathbf{c} - h\hat{z})}{2h} \right] $$
For Sobel, the specific kernel weights are not detailed in the provided sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vector3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vector3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vector3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vector3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vector3(self.x/s, self.y/s, self.z/s)
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5
    def normalized(self):
        l = self.length()
        return self / l if l > 1e-8 else Vector3(0.0, 0.0, 0.0)

def sample_volume(volume, p, h):
    ix = max(0, min(len(volume[0][0]) - 1, math.floor(p.x / h)))
    iy = max(0, min(len(volume[0]) - 1, math.floor(p.y / h)))
    iz = max(0, min(len(volume) - 1, math.floor(p.z / h)))
    return volume[iz][iy][ix]

def compute_gradient_selection(volume, coord, mode, h):
    if mode == 1: # GRADIENT_SOBEL
        # Sources do not provide Sobel kernel weights [G]
        grad = Vector3(0.0, 0.0, 0.0)
    else: # Central Difference
        dx = Vector3(h, 0.0, 0.0)
        dy = Vector3(0.0, h, 0.0)
        dz = Vector3(0.0, 0.0, h)
        gx = (sample_volume(volume, coord + dx, h) - sample_volume(volume, coord - dx, h)) / (2.0 * h)
        gy = (sample_volume(volume, coord + dy, h) - sample_volume(volume, coord - dy, h)) / (2.0 * h)
        gz = (sample_volume(volume, coord + dz, h) - sample_volume(volume, coord - dz, h)) / (2.0 * h)
        grad = Vector3(gx, gy, gz)
    return grad.normalized()
```

**Edge Cases and Pitfalls:**
- Noisy data may require more complex estimation schemes than simple central differences [S2, unofficial].
- Boundary handling is required when stencil neighbors fall outside the volume domain; common strategies include clamping or zero-padding [G].

## Subtopics

### [Cubic Shading](9681-cubic-shading.md)
Uses all 26 neighbors in a 3x3x3 window for smoother normals, distinct from the immediate 6-neighbor central difference.

### [Gradient Selection — Central/Forward/Backward](12132-gradient-selection-central-forward-backward.md)
Selects the finite difference scheme based on proximity to data boundaries, providing a fixed-grid alternative to interpolation.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]

## Background
Gradient estimation is fundamental to shaded volume rendering, where the normalized gradient vector substitutes for surface normals [S2, unofficial]. The magnitude of the gradient vector measures the “surfaceness” of a point, used to modulate opacity or interpolate between unshaded and shaded sample colors [S2, unofficial].

## Sources
[S1] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S2] PDF Volume Rendering - Isenberg, https://tobias.isenberg.cc/graphics/uploads/Class/07-volume-rendering.pdf, fetched 2026-10-28 (unofficial)
