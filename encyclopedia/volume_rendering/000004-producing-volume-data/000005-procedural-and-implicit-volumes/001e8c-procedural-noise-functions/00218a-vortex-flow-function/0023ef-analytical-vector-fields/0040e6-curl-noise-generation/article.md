# Curl Noise Generation

Also called: Curl texture generation, Divergence-free vector field from noise derivatives

## Overview
Curl noise generation produces a divergence-free vector field by computing the curl of a noise field, ensuring the resulting flow has no sources or sinks [S1, unofficial][S2]. This method is distinct from simulated fluid dynamics because it relies on the mathematical properties of noise derivatives rather than solving Navier-Stokes equations, making it suitable for generating smooth, organic flow patterns for particle advection or procedural texturing [S2].

## How it works
**Inputs and Outputs:** The method takes a position $\mathbf{p}$, a noise seed, a periodicity parameter `repeat`, and a finite difference step size $h$ as input [S1, unofficial]. The output is a 3D vector $\mathbf{v}$ representing the divergence-free velocity at that position [S1, unofficial][S2].

**Data Structures:** The underlying noise function returns a vector triplet $\mathbf{F} = (F_x, F_y, F_z)$ at a given position for 3D curl generation [S1, unofficial]. For 2D implementations, a single scalar noise channel is often sufficient if the vector field is constrained to a nonzero $F_z$ component [S2].

**Steps:**
1. **Define Step Size:** Set the finite difference step size $h$. A typical value is $h = 10^{-3}$ [S1, unofficial].
2. **Evaluate Noise Field:** Evaluate the underlying noise vector field $\mathbf{F}$ at six positions: $\mathbf{p} \pm (h, 0, 0)$, $\mathbf{p} \pm (0, h, 0)$, and $\mathbf{p} \pm (0, 0, h)$ [S1, unofficial].
3. **Compute Partial Derivatives:** Calculate the partial derivatives of the noise components with respect to $x, y, z$ using central finite differences [S1, unofficial]. For example:
   $$ \frac{\partial \mathbf{F}}{\partial x} \approx \frac{\mathbf{F}(\mathbf{p} + (h, 0, 0)) - \mathbf{F}(\mathbf{p} - (h, 0, 0))}{2h} $$
   This yields three component derivatives: $\frac{\partial F_x}{\partial x}, \frac{\partial F_y}{\partial x}, \frac{\partial F_z}{\partial x}$ [S1, unofficial]. Repeat for $y$ and $z$ directions [S1, unofficial].
4. **Calculate Curl:** Compute the curl of the vector field $\mathbf{F}$:
   $$ \nabla \times \mathbf{F} = \left( \frac{\partial F_z}{\partial y} - \frac{\partial F_y}{\partial z}, \frac{\partial F_x}{\partial z} - \frac{\partial F_z}{\partial x}, \frac{\partial F_y}{\partial x} - \frac{\partial F_x}{\partial y} \right) $$
   [S2].
5. **Normalize and Scale:** Normalize the resulting velocity vector by dividing by $\sqrt{2.0}$ and scale/bias the result to the range $[0, 1]$ for standard texture storage:
   $$ \mathbf{v}_{final} = \frac{\mathbf{v}}{\sqrt{2.0}} \times 0.5 + 0.5 $$
   [S1, unofficial].

**2D Simplification:** If the vector field is assumed to be independent of the vertical position $z$ (i.e., $\frac{\partial}{\partial z} = 0$), the curl simplifies to $(\frac{\partial F_z}{\partial y}, -\frac{\partial F_z}{\partial x}, \frac{\partial F_y}{\partial x} - \frac{\partial F_x}{\partial y})$ [S2]. If the field only has a nonzero $F_z$ component, the curl becomes $(\frac{\partial F_z}{\partial y}, -\frac{\partial F_z}{\partial x}, 0)$ [S2]. In this case, only a single scalar noise channel is required, and derivatives are computed over a 2D grid [S2]. The derivative approximation in texture space uses a distance of two pixels:
$$ \frac{\partial \text{Tex}}{\partial x} \approx \frac{\text{Tex}(x+1, y) - \text{Tex}(x-1, y)}{2/\text{width}} $$
[S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def __truediv__(self, s): return Vec3(self.x / s, self.y / s, self.z / s)

def curl_noise(pos, seed, repeat, h=1e-3):
    """
    Computes curl noise at position pos using a Perlin noise vector field.
    Returns a vector in [0, 1] range.
    """
    # [G] Evaluate underlying noise function at p to return a 3D vector triplet F = (Fx, Fy, Fz)
    def noise_field(p):
        pass  # Implementation depends on the specific noise library; returns Vec3

    # Evaluate noise at neighbors for central differences
    p_xp = pos + Vec3(h, 0.0, 0.0)
    p_xm = pos - Vec3(h, 0.0, 0.0)
    p_yp = pos + Vec3(0.0, h, 0.0)
    p_ym = pos - Vec3(0.0, h, 0.0)
    p_zp = pos + Vec3(0.0, 0.0, h)
    p_zm = pos - Vec3(0.0, 0.0, h)

    F_xp = noise_field(p_xp)
    F_xm = noise_field(p_xm)
    F_yp = noise_field(p_yp)
    F_ym = noise_field(p_ym)
    F_zp = noise_field(p_zp)
    F_zm = noise_field(p_zm)

    # Compute partial derivatives of the noise vector field F
    dFdx = (F_xp - F_xm) / (2.0 * h)
    dFdy = (F_yp - F_ym) / (2.0 * h)
    dFdz = (F_zp - F_zm) / (2.0 * h)

    # Calculate Curl components: curl = (dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy)
    curl_x = dFdy.z - dFdz.y
    curl_y = dFdz.x - dFdx.z
    curl_z = dFdx.y - dFdy.x

    velocity = Vec3(curl_x, curl_y, curl_z)

    # Normalize and scale to [0, 1]
    velocity = velocity / math.sqrt(2.0)
    velocity = velocity * 0.5 + Vec3(0.5, 0.5, 0.5)

    return velocity
```

**Edge Cases and Pitfalls:**
- **Texture Storage:** If storing the result in standard 8-bit per channel formats (e.g., RGBA32), the values must be encoded from $[-1, 1]$ to $[0, 1]$ using `encoded = 0.5 * (value + 1)` and decoded using `decoded = 2 * encoded - 1` [S2].
- **2D Assumption:** The 2D simplification assumes no variation in the $z$-direction [S2]. If the scene requires 3D flow, the full 3D curl must be used [S2].

## Operating characteristics
**Time and Memory Complexity:** The method requires evaluating the underlying noise function 6 times per query for 3D curl, or 4 times for 2D curl [S1, unofficial][S2]. Noise evaluation is typically $O(1)$ per point [G]. Memory usage is minimal if computed on-the-fly; if precomputed as a texture, it scales with the resolution of the noise grid [S1, unofficial][S2].

**Strengths and Limitations:**
- **Strengths:** Guarantees divergence-free flow, which prevents particles from clumping or diverging unnaturally [S2]. It generates smooth flow effects for particles without tracking trajectories [S2].
- **Limitations:** The flow is not physically accurate in terms of pressure or viscosity [G].

**When to Use:** Use for particle advection, procedural cloud textures, or any scenario requiring smooth, organic, divergence-free motion without the cost of simulation [S2].

## Background
Curl noise is widely used in computer graphics for simulating natural phenomena like smoke, clouds, and water surfaces where mass conservation (divergence-free property) is visually important [S2]. The method leverages the fact that the curl of any vector field is divergence-free ($\nabla \cdot (\nabla \times \mathbf{F}) = 0$) [S1, unofficial][S2].

## Sources
[S1] sixthsurge/volume-noise-generator, https://github.com/sixthsurge/volume-noise-generator, fetched 2026-10-27 (unofficial)
[S2] Noise Textures, https://github.com/TylerDodds/VolumetricCloudsTutorial/blob/master/Assets/VolumetricCloudsTutorial/CloudDensity/NoiseTextures/NoiseTextures.md, fetched 2026-10-29
