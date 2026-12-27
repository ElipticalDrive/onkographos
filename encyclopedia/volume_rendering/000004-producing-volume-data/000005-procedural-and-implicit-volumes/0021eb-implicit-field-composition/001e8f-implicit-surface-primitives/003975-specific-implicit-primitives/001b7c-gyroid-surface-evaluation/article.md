# Gyroid Surface Evaluation

Also called: Gyroid TPMS, Gyroid Triply Periodic Minimal Surface, TPMS Gyroid

## Overview
The Gyroid Surface Evaluation method computes the Signed Distance Function (SDF) for a Triply Periodic Minimal Surface (TPMS) gyroid, a complex, non-intersecting periodic geometry [S1, S2, unofficial]. It differs from simple primitives by providing a continuous, differentiable field suitable for ray marching or voxelization, distinct from the [Torus Implicit Function](1322-torus-implicit-function.md) or [Soft Objects](20725-soft-objects.md) which model different topological structures.

## How it works
**Inputs:**
- Query point $p = (x, y, z)$ in world or local space.
- Parameters vector `params`:
  - `params.z`: Frequency scale ($freq$).
  - `params.w`: Thickness threshold ($T$).

**Outputs:**
- Scalar distance value $d$.

**Data Structures:**
- No persistent data structures; the function is stateless and evaluates per-query point.

**Steps:**
1. **Extract Parameters:**
   - Let $freq = \text{params.z}$.
   - Let $T = \text{params.w}$.
   - If $freq \le 0$, set $freq = 1.0$ [S2, unofficial].

2. **Scale Coordinates:**
   - Compute scaled coordinates $q = p \times freq$.
   - $q_x = x \cdot freq$
   - $q_y = y \cdot freq$
   - $q_z = z \cdot freq$

3. **Evaluate Gyroid Field:**
   - Compute the scalar field value $g$ using the trigonometric identity:
     $$g = \sin(q_x)\cos(q_y) + \sin(q_y)\cos(q_z) + \sin(q_z)\cos(q_x)$$
   - This corresponds to the standard TPMS gyroid equation [S1, S2, unofficial].

4. **Compute Distance Estimator:**
   - The distance is approximated by normalizing the deviation from the zero level set by the gradient magnitude.
   - The gradient magnitude $|\nabla g|$ for the gyroid is approximately 1.5 [S2, unofficial].
   - Calculate the signed distance:
     $$d = \frac{|g| - T}{1.5}$$
   - Note: The source [S2, unofficial] uses $|g| - T$, implying the surface is defined at $|g| = T$. The sign of $d$ indicates whether the point is inside ($d < 0$) or outside ($d > 0$) the shell defined by thickness $T$ [S2, unofficial].

**Parameters:**
- `scale` (or `freq`): Controls the repetition rate of the gyroid pattern. Default value is 4.5 [S1, unofficial].
- `thickness` (or `T`): Defines the thickness of the gyroid shell.

**Edge Cases and Pitfalls:**
- **Zero Frequency:** If $freq \le 0$, the scaling is undefined. The implementation must clamp or default to 1.0 to prevent division by zero or infinite repetition [S2, unofficial].
- **Gradient Approximation:** The denominator 1.5 is an approximation of the maximum gradient magnitude $|\nabla g|$. The actual gradient varies with position, so this is an approximate SDF, not an exact one. This may cause minor artifacts in ray marching convergence near the surface [S2, unofficial].
- **Precision:** For very high frequencies, floating-point precision in sine/cosine evaluations may introduce noise.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_gyroid(p: Vector3, params: Vector4) -> float:
    # Extract parameters
    freq = params.z
    thickness = params.w
    
    # Handle invalid frequency
    if freq <= 0.0:
        freq = 1.0
        
    # Scale point
    q = p * freq
    qx, qy, qz = q.x, q.y, q.z
    
    # Evaluate gyroid field g(p)
    # g = sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)
    g = (sin(qx) * cos(qy) + 
         sin(qy) * cos(qz) + 
         sin(qz) * cos(qx))
         
    # Compute approximate SDF
    # Denominator 1.5 approximates |grad(g)|
    distance = (abs(g) - thickness) / 1.5
    
    return distance
```

## Subtopics

### Gyroid Mesh Extraction
Converting the scalar field to a mesh using Marching Cubes or similar algorithms. See [Specific Implicit Primitives](8499-specific-implicit-primitives.md) for general extraction principles.

### Gyroid Volume Texturing
Using the gyroid field as a procedural noise or density function for volumetric rendering. See [Procedural and Implicit Volumes](1801-procedural-and-implicit-volumes.md).

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point. Requires 3 sine, 3 cosine, and several arithmetic operations.
- **Memory Complexity:** $O(1)$. No auxiliary data structures.
- **Strengths:**
  - Analytically defined, allowing infinite resolution.
  - Smooth, continuous derivatives (except at the absolute value kink if not smoothed, but the SDF approximation handles this).
  - Periodic structure allows seamless tiling.
- **Limitations:**
  - The SDF is approximate due to the constant gradient denominator. Exact SDFs for TPMS are complex and not provided in the sources.
  - High-frequency gyroids require small step sizes in ray marching to avoid missing the surface.
- **When to use:** Ideal for generating complex, organic, porous structures for architectural visualization, material science simulation, or artistic fractals.
- **When not to use:** When exact distance metrics are critical for collision detection or when the geometry requires sharp features not present in minimal surfaces.

## Background
The gyroid is a Triply Periodic Minimal Surface (TPMS) discovered by Alan Schoen in 1970 [S1, S2, unofficial]. It is characterized by its zero mean curvature and periodicity in three dimensions. In computer graphics, it is used for procedural geometry generation due to its aesthetic complexity and mathematical elegance. The specific implementation using the gradient approximation for SDF is common in real-time rendering contexts [S2, unofficial].

## Sources
[S1] nff747/marching-cubes-wgsl, https://github.com/nff747/marching-cubes-wgsl, fetched 2026-10-27 (unofficial)
[S2] g8r-b8/octonion_fractals, https://github.com/g8r-b8/octonion_fractals, fetched 2026-11-06 (unofficial)
