# Specific Implicit Primitives


## Overview
Specific Implicit Primitives are concrete mathematical functions used to define scalar fields for procedural volume rendering and ray marching [G]. They solve the problem of generating complex geometry without storing discrete mesh or voxel data by evaluating a signed distance or field function $f(\vec{x})$ on demand [G]. This family is distinguished from its siblings by providing closed-form, analytically defined primitives (such as tori, soft objects, and gyroids) rather than composite fields or generic sampling routines [G].

## Shared principles
This family builds on [Implicit Surface Primitives](1800-implicit-surface-primitives.md) [G]. All members evaluate a scalar field $f: \mathbb{R}^3 \to \mathbb{R}$ at a query point $\vec{x}$ to determine the distance to the implicit surface or the density of the volume [G]. The core mechanism relies on the property that the surface is the locus where $f(\vec{x}) = 0$ (or a specific isovalue) [G]. Unlike generic implicit function evaluators, these primitives offer optimized, closed-form solutions for specific geometric shapes, with some leveraging squared distances to avoid expensive square root operations [S4, unofficial].

## Subtopics

### [Torus Implicit Function](1322-torus-implicit-function.md)
The Torus Implicit Function computes the exact signed distance from a query point $\vec{p}$ to the surface of a torus defined by a major radius $R$ and a minor radius $r$ [G]. It is distinguished from sibling methods like [Soft Objects](20725-soft-objects.md) by providing a sharp, exact signed distance field (SDF) rather than a blurred field, ensuring stable gradient-based rendering [G]. It is chosen when toroidal geometry is required without the overhead of mesh storage [G].

**Inputs and Outputs:**
- Input: Query point $\vec{p} = (p_x, p_y, p_z) \in \mathbb{R}^3$.
- Input: Torus parameters. Two conventions exist: major radius $R$ and minor radius $r$, or diameter $t_x = 2R$ and thickness $t_y = 2r$.
- Output: Scalar $d$, the signed distance. $d < 0$ inside, $d = 0$ on surface, $d > 0$ outside.

**Formulas and Steps:**
The exact signed distance function for a torus centered at the origin, aligned with the Y-axis (torus lies in the XZ plane):
1. Compute the radial distance from the query point to the torus symmetry axis in the XZ plane: $\rho = \sqrt{p_x^2 + p_z^2}$.
2. Construct a 2D vector $\vec{q}$ representing the distance from the point to the centerline of the tube: $q_x = \rho - R$, $q_y = p_y$. When using diameter/thickness parameters, $q_x = \rho - t_x$ and $q_y = p_y$.
3. Compute the signed distance: $d = \sqrt{q_x^2 + q_y^2} - r$. When using diameter/thickness parameters, $d = \sqrt{q_x^2 + q_y^2} - t_y$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sd_torus(p: tuple, R: float, r: float) -> float:
    """
    Computes the exact signed distance from point p to a torus.
    
    Args:
        p: (px, py, pz) query point.
        R: Major radius (distance from center of tube to center of torus).
        r: Minor radius (radius of the tube).
        
    Returns:
        Signed distance. Negative if inside, positive if outside.
    """
    px, py, pz = p
    
    # 1. Calculate radial distance from the Y-axis (torus lies in XZ plane)
    rho = math.sqrt(px * px + pz * pz)
    
    # 2. Calculate 2D distance to the centerline of the tube
    qx = rho - R
    qy = py
    
    # 3. Calculate the final signed distance
    dist_to_centerline = math.sqrt(qx * qx + qy * qy)
    
    return dist_to_centerline - r
```

**Edge Cases and Pitfalls:**
- **Singularity at Axis:** When $\rho = 0$ (point lies on the Y-axis), the SDF formula remains numerically stable as $q_x = -R$. However, computing the gradient $\nabla d$ requires a guard like `max(rho, 1e-12)` to avoid division by zero [G].
- **Parameter Convention:** Sources vary between radii and diameter/thickness definitions. Implementations must consistently apply the chosen convention to avoid scale errors [G].

### [Soft Objects](20725-soft-objects.md)
Soft Objects are a class of implicit surface primitives defined by a bounded field function attributed to the Wyvill brothers. They solve the problem of creating smooth, organic shapes that can be easily morphed and deformed by adjusting control primitive attributes [G]. Unlike [Meta Balls](1017-metaball-field-evaluation.md), which require square root computations for distance normalization, Soft Objects rely solely on squared distances, offering a slight computational advantage.

**Inputs and Outputs:**
- Input: A query point $\vec{x}$ in 3D space, and parameters for a control primitive: scaling factor $a$ and maximum influence distance $b$.
- Output: A scalar field value $f(\vec{x})$ representing the contribution of the primitive to the total volume field.

**Method:**
The field function is derived from the first few terms of a series expansion of an exponential function, truncated to restrict the range of influence.

1. Calculate the squared Euclidean distance $d^2$ between the query point $\vec{x}$ and the center of the control primitive $\vec{c}$:
   $$ d^2 = \|\vec{x} - \vec{c}\|^2 $$
2. Check if the distance exceeds the maximum influence range $b$. If $d^2 > b^2$, the contribution is zero:
   $$ f(\vec{x}) = 0 $$
3. Otherwise, compute the normalized distance ratio $r = d / b$ and evaluate the polynomial:
   $$ f(\vec{x}) = a \left( 1 - 3r^2 + 3r^4 - r^6 \right) $$

**Parameters:**
- $a$: Scaling factor. Determines the magnitude of the field contribution. Can be negative to turn the primitive into a subtractive volume.
- $b$: Maximum distance. The control primitive has no influence after distance $b$.

**Edge Cases and Pitfalls:**
- **Precision:** The use of squared distances avoids the computational cost and potential precision issues of square roots required by Meta balls.
- **Boundaries:** The function is continuous and smoothly changing, ensuring no discontinuities at the boundary $d=b$.
- **Subtraction:** Setting $a < 0$ turns the primitive into a subtractive volume, allowing for constructive geometry operations.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def soft_object_field(x, c, a, b):
    """
    Evaluate the Soft Object field function.
    
    Args:
        x: Query point (vec3)
        c: Primitive center (vec3)
        a: Scaling factor (float)
        b: Maximum influence radius (float)
        
    Returns:
        Scalar field value (float)
    """
    # Compute squared distance
    dx = x.x - c.x
    dy = x.y - c.y
    dz = x.z - c.z
    d_sq = dx*dx + dy*dy + dz*dz
    
    # Check influence radius
    if d_sq > b * b:
        return 0.0
    
    # Compute distance
    d = math.sqrt(d_sq)
    
    # Normalized distance
    r = d / b
    
    # Evaluate polynomial: 1 - 3r^2 + 3r^4 - r^6
    r2 = r * r
    r4 = r2 * r2
    r6 = r4 * r2
    
    value = a * (1.0 - 3.0 * r2 + 3.0 * r4 - r6)
    
    return value
```

### Gyroid Surface Evaluation
- **Definition:** Evaluates the scalar field for a Triply Periodic Minimal Surface (TPMS) Gyroid at point $(x,y,z)$ [S1, unofficial].
- **Formula:** $f(x,y,z) = \sin(sx)\cos(sy) + \sin(sy)\cos(sz) + \sin(sz)\cos(sx)$, where $sx = x \cdot scale, sy = y \cdot scale, sz = z \cdot scale$ [S1, unofficial].
- **Parameter:** `scale`: The scaling factor for the gyroid coordinates. Default value is 4.5 [S1, unofficial].

### Thin Shell Implicit Function
- **Definition:** Implicit function for a thin spherical shell: $f(p) = |x^2+y^2+z^2 - r^2| - \epsilon$ [S2, unofficial].
- **Parameter:** `radius`: Sphere radius for the shell, default 1.0 [S2, unofficial].
- **Parameter:** `epsilon`: Half-thickness of the shell, default 1e-3 [S2, unofficial].

### Rectangular Prism Generation
- **Definition:** Generates a rectangular prism centered at the origin [S3, unofficial].
- **Parameter:** `x, y, z`: prism dimensions. Default: 5x5x5. Even dimensions round up to next odd number [S3, unofficial].
- **Layout:** Returns a data.frame of voxel coordinates [S3, unofficial].
- **Pitfall:** Only odd side lengths are generated. Even dimensions are rounded up to the next odd number due to integer coordinate quantization [S3, unofficial].

### Meta Balls
- **Definition:** A bounded field function where control primitives have no influence after a maximum distance 'b', solving the computational expense of infinite-range functions [S4, unofficial].
- **Step:** Osaka University graduate students implemented a piecewise quadratic approximation to the Gaussian for faster ray-surface intersection testing, avoiding iterative root finders by solving a quadratic equation [S4, unofficial].
- **Parameter:** 'a' is a scaling factor; 'b' is the maximum distance a control primitive contributes to the field [S4, unofficial].
- **History:** Term 'metaballs' (or misspelled 'meatballs') was used by people at Osaka University and Toyo Links in Japan [S4, unofficial].

### Blobby Molecules
- **Definition:** A field function attributed to Jim Blinn, modeled after electron density fields, using a Gaussian curve centered at the origin [S4, unofficial].
- **Pitfall:** The field function extends to infinity, requiring summation of contributions from all control primitives for any point calculation, which becomes computationally expensive as the number of primitives increases [S4, unofficial].
- **History:** Proposed by Jim Blinn for animating DNA for Carl Sagan's COSMOS TV Series, where each atom was approximated by a Gaussian potential [S4, unofficial].

## Background
The concept of implicit surfaces and field functions originated in the early 1980s [G]. Jim Blinn proposed using Gaussian potentials to approximate atoms for animating DNA for Carl Sagan's COSMOS TV Series, creating "blobby models" [S4, unofficial]. Shortly thereafter, researchers at Osaka University and Toyo Links in Japan adopted these techniques, coining the term "metaballs" (or "meatballs") [S4, unofficial]. To address the computational cost of infinite-range Gaussian fields, Osaka University students implemented bounded field functions, including piecewise quadratic approximations [S4, unofficial]. The Wyvill brothers introduced "Soft Objects," which use a truncated exponential series expansion, offering computational advantages by relying on squared distances [S4, unofficial]. These primitives form the foundation of procedural geometry in volume rendering and ray marching [G].

## Sources
[S1] nff747/marching-cubes-wgsl, https://github.com/nff747/marching-cubes-wgsl, fetched 2026-10-27 (unofficial)
[S2] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S3] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
[S4] Implicit surfaces - Paul Bourke, https://paulbourke.net/geometry/implicitsurf/, fetched 2026-10-28 (unofficial)
