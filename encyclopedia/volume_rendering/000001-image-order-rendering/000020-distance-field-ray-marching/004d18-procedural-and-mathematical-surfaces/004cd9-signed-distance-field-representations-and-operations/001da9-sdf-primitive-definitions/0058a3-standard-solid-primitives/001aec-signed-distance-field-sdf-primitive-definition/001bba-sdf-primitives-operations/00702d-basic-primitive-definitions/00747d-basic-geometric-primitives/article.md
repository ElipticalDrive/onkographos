# Basic Geometric Primitives
## Overview
Basic Geometric Primitives provide exact or approximate Euclidean distance functions for simple shapes such as spheres, boxes, and planes [G]. They define implicit volumes for ray marching by returning a scalar field where the zero-level set corresponds to the surface, negative values indicate the interior, and positive values indicate the exterior [G]. Unlike higher-level procedural surfaces, these primitives offer closed-form analytical solutions with low computational cost, serving as the atomic elements for Constructive Solid Geometry (CSG) and complex scene composition [G].

## Shared principles
All basic SDF primitives share the following mathematical and operational properties:

1. **Signed Distance Definition**: The function $d(\mathbf{p})$ returns the Euclidean distance from a query point $\mathbf{p}$ to the surface of the primitive [G]. The sign indicates spatial relationship: $d(\mathbf{p}) < 0 \implies \mathbf{p}$ is inside, $d(\mathbf{p}) = 0 \implies \mathbf{p}$ is on the surface, $d(\mathbf{p}) > 0 \implies \mathbf{p}$ is outside [G]. This metric property provides a safe lower bound for the step size in sphere tracing, ensuring the ray does not overshoot the surface [G].

2. **Coordinate Space Transformation**: Primitives are typically defined in a local coordinate system (e.g., centered at the origin, axis-aligned) [G]. To evaluate a primitive in world space, the query point $\mathbf{p}_{world}$ must be transformed into the primitive's local space using the inverse of the transformation matrix $M$: $\mathbf{p}_{local} = M^{-1} \mathbf{p}_{world}$ [G]. The SDF is then evaluated as $d(\mathbf{p}_{local})$ [G]. For non-uniform scaling, additional correction is required to maintain the exact distance property, but for uniform scaling and rotation, the standard formula holds [Parent].

3. **Gradient and Normal Calculation**: The surface normal $\mathbf{n}$ at a point on the surface is given by the normalized gradient of the SDF: $\mathbf{n} = \frac{\nabla d(\mathbf{p})}{\|\nabla d(\mathbf{p})\|}$ [G]. For many primitives, the gradient can be computed analytically [G]. The function is continuous everywhere but the gradient (normal) is discontinuous at edges and corners [Parent].

4. **Composition via CSG**: Complex shapes are formed by combining primitives using Boolean operations, which correspond to specific SDF operations: Union $d_{union} = \min(d_1, d_2)$, Intersection $d_{intersect} = \max(d_1, d_2)$, and Subtraction $d_{sub} = \max(d_1, -d_2)$ [G]. These operations preserve the signed distance property only approximately for union, but exactly for intersection and subtraction if the primitives are convex [G].

## Subtopics

### [Signed Box Distance Function](1092-signed-box-distance-function.md)
Computes the exact Euclidean signed distance to an axis-aligned box [G]. It distinguishes itself by correctly calculating distances to edges and corners using the L2 norm, providing a safe lower bound for ray marching, unlike cheaper L1 approximations [G]. Choose it for efficient voxel-like or cubic geometry [G].

### [Plane Signed Distance Function](1102-plane-signed-distance-function.md)
Computes the distance to an infinite plane defined by a normal and offset [G]. It serves as a fundamental building block for ground planes and clipping boundaries [G]. Choose it for infinite surfaces or as a component in CSG operations [G].

### [Sphere Signed Distance Function](1237-sphere-signed-distance-function.md)
Computes the exact Euclidean distance to a sphere [G]. It is the simplest closed-form SDF and provides the tightest lower bound for spherical objects [G]. Choose it for balls, planets, or as a component in more complex shapes (e.g., capsules) [G].

### [Ellipsoid Signed Distance Function](2397-ellipsoid-signed-distance-function.md)
Computes the distance to a tri-axial ellipsoid [G]. It differs from the sphere by handling anisotropic scaling via three independent semi-axes [G]. Choose it for stretched or compressed spherical objects [G].

### [Capsule Signed Distance Function](2439-capsule-signed-distance-function.md)
Computes the distance to a cylinder capped with hemispheres [G]. It solves the problem of representing tubular structures efficiently [G]. Choose it for limbs, pipes, or organic tube-like geometry [G].

### [Cone Signed Distance Function](2594-cone-signed-distance-function.md)
Computes the distance to a capped cone [G]. It is distinguished by its handling of the conical slope and base capping [G]. Choose it for conical objects like funnels or party hats [G].

### [Segment Signed Distance Function](2679-segment-signed-distance-function.md)
Computes the distance to a finite line segment [G]. It differs from infinite line functions by correctly handling endpoints [G]. Choose it for 1D features or as a component in more complex primitives (e.g., capsules are segments with radius) [G].

## Background
The concept of Signed Distance Fields for ray marching was popularized by Inigo Quilez in his online articles and shaders [G]. The mathematical foundation relies on the properties of Euclidean distance metrics [G]. Formulations for boxes (using the L2 norm of clamped differences) and spheres are standard in real-time graphics and procedural generation [G]. The ellipsoid SDF accurate formula improves upon simpler approximations [G]. Capsule and cone SDFs project 3D points onto 2D profiles and compute 2D distances [G]. These primitives are widely used in real-time ray marching, collision detection, and procedural texture generation [G].

## Sources
