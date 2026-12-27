# Standard Solid Primitives
## Overview
Standard Solid Primitives are analytical Signed Distance Functions (SDFs) that return the exact Euclidean distance from a query point to the surface of basic geometric shapes, serving as the atomic building blocks for procedural geometry in distance-field ray marching [SDF Primitive Definition](890-signed-distance-field-sdf-primitive-definition.md). Unlike mesh-based representations, these primitives provide exact distances with minimal computational cost, enabling the construction of complex scenes through Boolean composition and transformation [G]. This method is distinguished from [Distance to Natural Quadrics](1559-distance-to-natural-quadrics.md) by providing exact distances for standard shapes rather than approximations for complex quadrics [G].

## Shared principles
All standard solid primitives share the following mechanism and mathematical properties:
1. **Signed Distance Output**: The function $d(\mathbf{p})$ returns a scalar float representing the shortest Euclidean distance from the query point $\mathbf{p}$ to the surface. The sign indicates the region: negative inside the object, positive outside, and zero on the surface [SDF Primitive Definition](890-signed-distance-field-sdf-primitive-definition.md).
2. **Lipschitz Condition**: To guarantee safe ray marching steps (sphere tracing), the SDF must satisfy the Lipschitz condition with constant 1, meaning $|d(\mathbf{p}_1) - d(\mathbf{p}_2)| \le \|\mathbf{p}_1 - \mathbf{p}_2\|$ [G]. This ensures that the distance value is a valid lower bound to the surface, preventing the ray from tunneling through geometry [G].
3. **Coordinate Space**: Primitives are typically defined in local space centered at the origin, with the Y-axis as 'up' [SDF Primitive Definition](890-signed-distance-field-sdf-primitive-definition.md). To place a primitive in the world, the query point $\mathbf{p}$ is transformed into the primitive's local space using the inverse of the world transformation matrix $M^{-1}$ [G].
4. **Analytical Closed-Form**: The distance is computed via direct algebraic formulas involving vector norms, dot products, and component-wise operations, avoiding iterative solvers or mesh traversal [SDF Primitive Definition](890-signed-distance-field-sdf-primitive-definition.md).

## Subtopics

### [Signed Distance Field (SDF) Primitive Definition](890-signed-distance-field-sdf-primitive-definition.md)
A comprehensive definition of SDF primitives, covering the core formulas for spheres, boxes, cylinders, tori, planes, capsules, and generalized distance functions (GDFs) for polyhedra. It details the data structures (structs for parameters) and edge cases such as non-closed-form SDFs and performance pitfalls in GDF loops. Choose this when implementing the full suite of basic primitives and needing robust handling of corners and caps.

### [Distance to Natural Quadrics](1559-distance-to-natural-quadrics.md)
Focuses specifically on the exact analytical SDFs for spheres, infinite/capped cylinders, cones, and tori. It distinguishes itself by providing detailed derivations for cones (including divergence angle handling) and emphasizing the coordinate alignment for tori. Choose this when you need precise implementations of quadric surfaces, particularly cones, and their specific parameterizations.

### Cylindrical SDF Primitives
A technique for rendering implicit geometry defined by SDFs using ray marching, specifically for a cap cylinder shape [S1, unofficial].

**Definition**: The method defines a `capCylinder` function that computes the distance to a capped cylinder by evaluating the point against a 2D rectangle defined by the radius and half-height in a transformed coordinate space [S1, unofficial].

**Steps**:
1. Define the `capCylinder` function:
   $$ d = \text{abs}(\text{vec2f}(\|\mathbf{p}_{yz}\|, p_x)) - \text{vec2}(r, h) $$
   $$ \text{return } \min(\max(d_x, d_y), 0.) + \|\max(d, \text{vec2f}(0.))\| $$
   This formula calculates the distance to the outer cylinder surface and the caps [S1, unofficial].
2. Calculate distances to outer and inner cylinders using this function, offsetting the query point $\mathbf{p}$ by the cylinder centers [S1, unofficial].
3. Combine distances using a boolean-like SDF operation (e.g., `max(-d1, d2)`) to create hollow or nested structures [S1, unofficial].
4. Compute normals using finite differences with a small step $h=0.001$ and a specific kernel [S1, unofficial].
5. Ray march the geometry, initializing distance $d$, step size $t$, and a counter, looping while $d > 0.001$ and counter < 30 [S1, unofficial].

**Parameters**:
* **OUTER_RADIUS**: Radius of the outer cylinder, value 0.4255 [S1, unofficial].
* **INNER_RADIUS**: Radius of the inner cylinder (light source), value 0.385 [S1, unofficial].
* **LIGHT_POS**: X-offset for the inner cylinder, value 0.035 [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
