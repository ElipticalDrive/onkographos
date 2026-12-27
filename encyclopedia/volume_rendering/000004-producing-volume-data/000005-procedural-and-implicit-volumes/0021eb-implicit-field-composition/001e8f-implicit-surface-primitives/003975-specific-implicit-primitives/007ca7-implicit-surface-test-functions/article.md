# Implicit Surface Test Functions

Also called: Test functions

## Overview
Implicit Surface Test Functions are a collection of mathematical functions defining scalar fields for generating test grids and implicit surfaces [S1, unofficial]. They provide analytically defined scalar fields with known topological properties for algorithm validation [G].

## How it works
### Inputs and Outputs
- **Input**: A 3D coordinate vector $\mathbf{p} = (x, y, z)$.
- **Output**: A scalar value $v = f(x, y, z)$.

### Data Structures
No persistent data structures are required; the functions are stateless and computed on-the-fly [G].

### Formulas and Definitions
The following functions are defined in the source material [S1, unofficial]. All trigonometric functions use radians. $\phi$ is the golden ratio [S1, unofficial].

1. **Sine Product Function**
   $$f_1(x,y,z) = \frac{\sin(xy) + \sin(yz) + \sin(xz)}{1 + x^2 + y^2 + z^2}$$

2. **Barth Sextic**
   $$Barthsextic(x,y,z) = 4(\phi^2 x^2 - y^2)(\phi^2 y^2 - z^2)(\phi^2 z^2 - x^2) - (1 + 2\phi)t^2$$
   Where $\phi = \frac{\sqrt{5}+1}{2}$ and $t = x^2 + y^2 + z^2 - 1$ [S1, unofficial].

3. **Four Gaussian**
   $$fourGaussian(x,y,z) = \sum_{c \in C} e^{-0.5 \|x-c\|^2}$$
   Where $C = \{(-1.5,-1.5,-1.5), (1.5,1.5,-1.5), (1.5,-1.5,1.5), (-1.5,1.5,1.5)\}$ [S1, unofficial].

4. **Cube Function**
   $$Cube_f(x,y,z) = 1 - \frac{1}{3} \max(|x|, |y|, |z|)$$

5. **Cylinder Function**
   $$Cylinder_f(x,y,z) = 1 - \frac{1}{3} \max(\sqrt{x^2+z^2}, \sqrt{2}|y|)$$

6. **Genus 2 Surface**
   $$Genus2(x,y,z) = y - x^2$$
   The source provides a specific polynomial expansion for this test case: let $t=y^2$, $x_2=x^2$, $z_2=z^2-1$, then $y = (2y(t-3x_2)-9z_2-8)z_2$ and $x = x_2+t$. The final value uses the modified $y$ and $x$ [S1, unofficial].

7. **Tangle Cube**
   $$TangleCube(x,y,z) = x(5-x) + y(5-y) + z(5-z) - 11.8$$
   Inputs are squared before evaluation: $x \leftarrow x^2$, $y \leftarrow y^2$, $z \leftarrow z^2$ [S1, unofficial].

8. **Three Tori**
   $$threeTori(x,y,z) = r - (t - 4R^2(x+y))(t - 4R^2(x+z))(t - 4R^2(y+z))$$
   Where $R^2=1$, $a^2=0.04$, $r=0.01$, and $t=(x^2+y^2+z^2+R^2-a^2)^2$ [S1, unofficial].

9. **Deco Cube**
   $$DecoCube(x,y,z) = ff - (t_1+z_2)(t_2+x_2)(t_3+y_2)$$
   Where $cc=1.3$, $c^2=2-cc^2$, $ff=0.02$, $x_2=x^2-1$, $y_2=y^2-1$, $z_2=z^2-1$, $t_1=x_2+y_2+c^2$, $t_2=y_2+z_2+c^2$, $t_3=z_2+x_2+c^2$ [S1, unofficial].

10. **Complex Polynomial**
    $$f(x,y,z) = 0.04 - t_1^2 - t_2^2 - t_3^2$$
    Where $t_1 = (2.92(x-1)x+1.7y)(y-0.88)$, $t_2 = (2.92(y-1)y+1.7z)(z-0.88)$, $t_3 = (2.92(z-1)z+1.7x)(x-0.88)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sine_product(x, y, z):
    denom = 1.0 + x*x + y*y + z*z
    return (math.sin(x*y) + math.sin(y*z) + math.sin(x*z)) / denom

def barth_sextic(x, y, z):
    phi = (math.sqrt(5) + 1) / 2
    t = x*x + y*y + z*z - 1.0
    return 4.0 * (phi*phi * x*x - y*y) * (phi*phi * y*y - z*z) * (phi*phi * z*z - x*x) - (1.0 + 2.0*phi) * t*t

def four_gaussian(x, y, z):
    centers = [(-1.5, -1.5, -1.5), (1.5, 1.5, -1.5), (1.5, -1.5, 1.5), (-1.5, 1.5, 1.5)]
    total = 0.0
    for cx, cy, cz in centers:
        dx, dy, dz = x - cx, y - cy, z - cz
        total += math.exp(-0.5 * (dx*dx + dy*dy + dz*dz))
    return total

def cube_f(x, y, z):
    return 1.0 - (1.0/3.0) * max(abs(x), abs(y), abs(z))

def cylinder_f(x, y, z):
    rad = math.sqrt(x*x + z*z)
    return 1.0 - (1.0/3.0) * max(rad, math.sqrt(2.0) * abs(y))

def genus2(x, y, z):
    t = y*y
    x2 = x*x
    z2 = z*z - 1.0
    y_new = (2.0*y*(t - 3.0*x2) - 9.0*z2 - 8.0)*z2
    x_new = x2 + t
    return y_new - x_new*x_new

def tangle_cube(x, y, z):
    x2, y2, z2 = x*x, y*y, z*z
    return x2*(5.0-x2) + y2*(5.0-y2) + z2*(5.0-z2) - 11.8

def three_tori(x, y, z):
    R2, a2, r = 1.0, 0.04, 0.01
    t = (x*x + y*y + z*z + R2 - a2)
    t = t * t
    return r - (t - 4.0*R2*(x+y)) * (t - 4.0*R2*(x+z)) * (t - 4.0*R2*(y+z))

def deco_cube(x, y, z):
    cc, c2, ff = 1.3, 2.0 - 1.3*1.3, 0.02
    x2, y2, z2 = x*x - 1.0, y*y - 1.0, z*z - 1.0
    t1 = x2 + y2 + c2
    t2 = y2 + z2 + c2
    t3 = z2 + x2 + c2
    return ff - (t1 + z2) * (t2 + x2) * (t3 + y2)

def complex_poly(x, y, z):
    t1 = (2.92*(x-1.0)*x + 1.7*y) * (y-0.88)
    t2 = (2.92*(y-1.0)*y + 1.7*z) * (z-0.88)
    t3 = (2.92*(z-1.0)*z + 1.7*x) * (x-0.88)
    return 0.04 - t1*t1 - t2*t2 - t3*t3

def ray_march(origin, direction, func, max_steps=1000, step_size=0.01, threshold=0.001):
    t = 0.0
    for _ in range(max_steps):
        p = (origin[0] + t*direction[0], origin[1] + t*direction[1], origin[2] + t*direction[2])
        val = func(p[0], p[1], p[2])
        if abs(val) < threshold:
            return t
        t += step_size
    return -1.0
```

### Parameters and Edge Cases
- **Precision**: Functions like `Barthsextic` and `DecoCube` involve high-degree polynomials and small constants (e.g., $ff=0.02$) [S1, unofficial]. Double precision is recommended to avoid cancellation errors near the isosurface [G].
- **Boundaries**: The `sine_product` function decays at infinity due to the denominator. `fourGaussian` is bounded and decays exponentially [G].
- **Degenerate Input**: No specific degenerate inputs are noted, but division by zero is avoided in `sine_product` as the denominator is $\ge 1$ [G].

## Operating characteristics
- **Time Complexity**: $O(1)$ per query point [G]. The cost is dominated by the number of arithmetic operations and transcendental functions (sin, exp, sqrt) [G].
- **Memory Complexity**: $O(1)$. No storage is required for the field definition [G].
- **Strengths**: Analytical derivatives can often be computed exactly, aiding in gradient-based rendering. They provide known topological features (e.g., genus, number of components) for validation [G].
- **Limitations**: They do not represent natural phenomena directly. They are primarily for testing, not for artistic or realistic volume synthesis [G].
- **When to use**: Benchmarking ray marching accuracy, testing isosurface extraction algorithms (e.g., Marching Cubes), and validating numerical stability of volume rendering pipelines [G].

## Background
These functions originate from the field of geometric modeling and computer graphics testing [G]. They allow developers to verify that their rendering engines correctly handle complex topologies, oscillations, and sharp features [G].

## Sources
[S1] dvega68/MC33_c_header-only, https://github.com/dvega68/MC33_c_header-only, fetched 2026-11-04 (unofficial)
