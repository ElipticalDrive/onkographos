# Signed Box Distance Function

Also called: Box SDF, Box SDF v2, Rectangular (Axis-Aligned Box) SDF, SDF Box, SDF Cube, Signed Box, sdBox

## Overview
The Signed Box Distance Function computes the exact Euclidean signed distance from a query point $\mathbf{p}$ to the surface of an axis-aligned box centered at the origin [S9, unofficial][S12, unofficial]. It distinguishes interior from exterior space by returning negative values inside, zero on the surface, and positive values outside [S9, unofficial]. Unlike the cheaper half-space intersection approximation, which returns the distance to the nearest face or edge rather than the vertex for points outside corners [S15, unofficial], this method computes the true Euclidean distance [S13, unofficial][S14, unofficial]. It builds on [Basic Geometric Primitives](23026-basic-geometric-primitives.md) by exploiting symmetry to handle all octants uniformly without branching [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Query point $\mathbf{p} = (p_x, p_y, p_z) \in \mathbb{R}^3$ and half-extents vector $\mathbf{b} = (b_x, b_y, b_z) \in \mathbb{R}^3$ where $b_i > 0$ [S9, unofficial][S12, unofficial].
*   Output: Scalar signed distance $d \in \mathbb{R}$ [S9, unofficial].

**Data Structures:**
No complex data structures are required [G]. For boxes not centered at the origin or rotated, the query point is transformed into the box's local space using the inverse transformation matrix $M^{-1}$ as per [Basic Geometric Primitives](23026-basic-geometric-primitives.md) [G].

**Algorithm:**
The standard implementation (Version 2) calculates the distance by separating the inside and outside cases using the maximum component of the difference vector [S13, unofficial][S14, unofficial].

1.  Compute the difference vector $\mathbf{d_i}$ by subtracting the half-extents from the absolute coordinates of the point:
    $$ \mathbf{d_i} = |\mathbf{p}| - \mathbf{b} $$
    where $|\mathbf{p}|$ denotes the component-wise absolute value of $\mathbf{p}$ [G].

2.  Calculate the inside distance candidate $c$, which is the maximum component of $\mathbf{d_i}$:
    $$ c = \max(d_{i,x}, \max(d_{i,y}, d_{i,z})) $$
    This value represents the distance to the nearest face when the point is inside, as all components of $\mathbf{d_i}$ are negative, making $c$ negative [G].

3.  Determine if the point is inside or outside:
    *   If $c > 0$, the point is outside the box [G]. The distance is the Euclidean length of the positive components of $\mathbf{d_i}$:
        $$ d = \|\max(\mathbf{d_i}, \mathbf{0})\|_2 $$
    *   If $c \le 0$, the point is inside or on the surface [G]. The distance is simply $c$:
        $$ d = c $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_box(p_x, p_y, p_z, b_x, b_y, b_z):
    """
    Computes the signed distance to an axis-aligned box centered at the origin.
    
    Args:
        p_x, p_y, p_z: Query point coordinates.
        b_x, b_y, b_z: Half-extents of the box along each axis.
        
    Returns:
        Signed distance. Negative if inside, positive if outside.
    """
    # Step 1: Difference vector
    di_x = abs(p_x) - b_x
    di_y = abs(p_y) - b_y
    di_z = abs(p_z) - b_z
    
    # Step 2: Inside distance candidate (max component)
    c = max(di_x, max(di_y, di_z))
    
    # Step 3: Branch based on inside/outside
    if c > 0:
        # Outside: Euclidean distance to the closest edge/corner
        # max(di, 0) clamps negative components to 0
        outside_dist = (max(di_x, 0.0)**2 + max(di_y, 0.0)**2 + max(di_z, 0.0)**2)**0.5
        return outside_dist
    else:
        # Inside: Distance to the nearest face (negative value)
        return c
```

**Parameters:**
*   $\mathbf{b}$: Half-extents. For a $1 \times 1 \times 1$ box, $\mathbf{b} = (0.5, 0.5, 0.5)$ [S13, unofficial].

**Edge Cases and Pitfalls:**
*   **Corner Artifacts:** A simpler approximation $d = \max(|\mathbf{p}| - \mathbf{b})$ (Algorithm 3.5 in [S13, unofficial]) underestimates the distance at corners, leading to smaller ray steps, slower convergence, and incorrect ambient occlusion (black dots) [S13, unofficial][S14, unofficial]. The Version 2 implementation above fixes this [S14, unofficial].
*   **Overestimation:** Overestimating the distance can cause the ray to pass through the surface or inaccurately estimate the surface position, negatively impacting ambient occlusion [S13, unofficial].
*   **Precision:** The function is continuous everywhere but the gradient (normal) is discontinuous at edges and corners [G].

## Subtopics

### [Unsigned Box Distance Function](3750-unsigned-box-distance-function.md)
Computes the Euclidean distance from a query point to the surface of an axis-aligned box, returning only non-negative values regardless of whether the point lies inside or outside. Unlike the Signed Box Distance Function, which distinguishes interior from exterior space, this method treats the box as a solid boundary where internal points are measured by their distance to the nearest face.

### [Box with Edge Rounding SDF](4004-box-with-edge-rounding-sdf.md)
Computes the signed distance to a box with rounded edges, defined by half-extents $\mathbf{b}$ and edge radius $e$. It differs from the Signed Box Distance Function by replacing sharp corners with spherical fillets.

### [Rectangle Signed Distance Function](4031-rectangle-signed-distance-function.md)
Computes the exact Euclidean distance from a query point to the boundary of an axis-aligned rectangle centered at the origin in 2D space. It differs from its siblings by operating strictly in 2D and returning a signed distance that is positive outside, negative inside, and zero on the boundary [G].

### [Oriented Box2D SDF](4370-oriented-box2d-sdf.md)
Computes the signed Euclidean distance from a 2D point to a line segment of arbitrary length and thickness, effectively representing a 2D box with rounded corners oriented along the segment axis. It differs from the Unsigned Box Distance Function by providing signed output and from the Signed Box Distance Function by operating in 2D with a specific segment-based orientation rather than a general 3D box.

### Oriented Box SDF
Computes the signed distance from a point to an Oriented Bounding Box (OBB) [S16, unofficial]. It transforms the input point into the box's local coordinate system, computes the distance to the unit box scaled by the box's dimensions, and adjusts for being inside or outside [S16, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$, as the calculation involves a fixed number of arithmetic operations including absolute value, subtraction, maximum, minimum, and vector length [G].
*   **Memory Complexity:** $O(1)$, since no auxiliary data structures are required [G].
*   **Strengths:** Provides the exact Euclidean distance, which is critical for accurate sphere tracing step sizes and correct ambient occlusion [S13, unofficial]. It is highly efficient to compute [G].
*   **Limitations:** The gradient is discontinuous at edges and corners, which can cause artifacts in normal-based shading if not handled [G].
*   **When to use:** When exact distance is required for sphere tracing or CSG operations involving boxes [G].
*   **When not to use:** When computational speed is prioritized over exact distance accuracy, cheaper approximations like the half-space intersection method are sufficient for ray marching [S15, unofficial].

## Background
The Signed Box Distance Function is a standard implicit surface primitive used in ray marching and implicit modeling [S2, unofficial]. The exact formulation (Version 2) is widely cited in computer graphics literature for ray marching, notably discussed in the context of ambient occlusion artifacts caused by distance underestimation [S13, unofficial][S14, unofficial]. The symmetry-based approach using absolute values is a standard technique attributed to Inigo Quilez [S2, unofficial]. The function is implemented in various SDF libraries and educational resources [S9, unofficial][S12, unofficial].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S2] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S3] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S4] AlerianEmperor/SDF-Sphere-Tracing, https://github.com/AlerianEmperor/SDF-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S5] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S6] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S7] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S8] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S9] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
[S10] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S11] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S12] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S13] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S14] GPU Ray Marching for Ambient Occlusion, https://www.scribd.com/document/520755804/imm6392, fetched 2026-10-28 (unofficial)
[S15] Volumetric Rendering: Signed Distance Functions - Alan Zucconi, https://www.alanzucconi.com/2016/07/01/signed-distance-functions/, fetched 2026-10-28 (unofficial)
[S16] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
