# Ray Structure

Also called: Ray Data Structure, Ray3D

## Overview
The Ray Structure is a class representing a ray in 3D space with an origin and a direction vector [S1, unofficial][S2, unofficial]. It provides a parametric representation to compute points along the ray and manages a valid parameter range [S1, unofficial][S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
The structure takes an origin point $\mathbf{o}$ and a direction vector $\mathbf{v}$ as inputs [S1, unofficial][S2, unofficial]. It outputs a parametric representation allowing the computation of any point $\mathbf{p}$ on the ray given a scalar distance $t$ [S1, unofficial].

**Data Structures and Layout:**
The core layout consists of two 3D vector fields:
1. `orig`: The ray origin, typically a 3-component floating-point vector (e.g., `point3` or `vec3`) [S2, unofficial].
2. `dir`: The ray direction, typically a 3-component floating-point vector [S2, unofficial].

Some implementations extend this with parametric bounds:
* `range_min`: Minimum valid $t$ value (default $10^{-5}$) [S3, unofficial].
* `range_max`: Maximum valid $t$ value (default $10^{30}$) [S3, unofficial].

A variant used in navigation and specific traversal contexts, `FOctreeRay`, stores six float members: `Tx0, Tx1, Ty0, Ty1, Tz0, Tz1` [S5, unofficial]. Another variant, `Ray` in [S4, unofficial], includes `depth` (u32, 4 bytes) and `time` (f32, 4 bytes) alongside `ori` (12 bytes) and `dir` (24 bytes), totaling 44 bytes.

**Numbered Steps:**
1. **Initialization:** Create the ray object. If using default constructors, initialize `orig` to $(0,0,0)$ and `dir` to $(0,0,-1)$ [S1, unofficial]. Parameterized constructors set the origin, normalize the direction, and set `range_min` and `range_max` to defaults of $10^{-5}$ and $10^{30}$ respectively [S3, unofficial].
2. **Normalization:** Normalize the direction vector $\mathbf{v}$ to unit length. If a specific length $L$ is required, scale the normalized vector: $\mathbf{v}_{final} = \frac{\mathbf{v}}{\|\mathbf{v}\|} \times L$ [S2, unofficial].
3. **Parameter Setting:** Set `range_min` to a small positive epsilon (e.g., $10^{-5}$) and `range_max` to a large value (e.g., $10^{30}$) [S3, unofficial].
4. **Point Evaluation:** To find the position at distance $t$, compute $\mathbf{p}(t) = \mathbf{o} + t \cdot \mathbf{v}$ [S1, unofficial][S2, unofficial][S3, unofficial].

**Formulas:**
* Point at $t$:
  $$ \mathbf{p}(t) = \mathbf{o} + t \mathbf{v} $$
* Normalized direction with length $L$:
  $$ \mathbf{v}_{norm} = \frac{\mathbf{v}}{\|\mathbf{v}\|} \cdot L $$

**Parameters:**
* `RAY_MIN_T`: $10^{-5}$ [S3, unofficial].
* `RAY_MAX_T`: $10^{30}$ [S3, unofficial].

**Edge Cases and Pitfalls:**
* **Zero Direction:** The direction vector must not be zero-length before normalization. Implementers should guard against $\|\mathbf{v}\| \approx 0$ to prevent division by zero [G].
* **Precision:** Using `range_min` prevents sampling exactly at the origin [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Ray:
    def __init__(self, origin=None, direction=None):
        if origin is None:
            self.orig = [0.0, 0.0, 0.0]
        else:
            self.orig = list(origin)

        if direction is None:
            self.dir = [0.0, 0.0, 0.0]
        else:
            self.dir = list(direction)

        self.range_min = 1e-5
        self.range_max = 1e30

        self._normalize()

    def _normalize(self):
        length = math.sqrt(sum(c**2 for c in self.dir))
        if length > 1e-9:
            self.dir = [c / length for c in self.dir]
        else:
            self.dir = [0.0, 0.0, 0.0]

    def at(self, t):
        return [
            self.orig[0] + t * self.dir[0],
            self.orig[1] + t * self.dir[1],
            self.orig[2] + t * self.dir[2]
        ]

    def set_length(self, length):
        current_len = math.sqrt(sum(c**2 for c in self.dir))
        if current_len > 1e-9:
            self.dir = [c / current_len * length for c in self.dir]
        else:
            self.dir = [0.0, 0.0, length]
```

## Subtopics

### [Ray Bundle](2179-ray-bundle.md)
A Ray Bundle groups ray origins, directions, and sampling parameters (sample points and lengths) into a single object, typically implemented as a collection of aligned tensors. It enables efficient vectorized operations and memory transfers for volume rendering pipelines.

### [RayBatch container](4187-raybatch-container.md)
The RayBatch container is a NumPy-style data structure for storing and sampling ray batches during training, supporting efficient indexing, slicing, and conversion to Mitsuba tensor types. It provides batch-level operations and explicit conversion logic to Mitsuba 3, distinguishing it from the generic [Ray Structure](4026-ray-structure.md) and the [Ray Bundle](2179-ray-bundle.md) [G].

### [Hit Record Structure](4953-hit-record-structure.md)
The Hit Record Structure is a data container used in ray tracing and volume rendering to store the geometric and material properties of a ray-surface intersection. It solves the problem of passing intersection context (position, normal, distance, and material identity) from the traversal phase to the shading phase. It is distinguished from sibling structures like [Ray Bundle](2179-ray-bundle.md) or [RayBatch container](4187-raybatch-container.md) by focusing on a single intersection event rather than batched ray state, and from [Plücker Ray Embedding](5132-pl-cker-ray-embedding.md) by storing the resulting hit point rather than the ray's projective coordinates [G].

### [Plücker Ray Embedding](5132-pl-cker-ray-embedding.md)
Plücker Ray Embedding parameterizes a 3D ray using Plücker coordinates to create a representation independent of scale, camera position, and focal length. It maps a ray defined by origin $\mathbf{o}$ and direction $\mathbf{v}$ into a 16-dimensional multivector using the cross product between the camera location and ray direction. Unlike extrinsic/intrinsic matrix parameterizations, this method enables robust modulation of camera poses to image features in neural rendering frameworks.

### [Z-list-buffer Ray Representation](11281-z-list-buffer-ray-representation.md)
The Z-list-buffer Ray Representation is a volume data storage format that stores voxel data as an array of rays, where each ray contains a list of sample points (position and normal) defining regions. It replaces traditional scalar fields to reduce storage and preserve sharp features. It supports any cell-based triangulation method. It is distinguished from sibling structures by its specific generation method using orthographic projection and a Z-buffer with a Z-list, which is faster than modified ray tracing for axis-aligned rays.

### [Ray Segments Spec](12496-ray-segments-spec.md)
Ray Segments Spec is a data structure representing ray segments. It stores segment values, endpoint flags, validity, chunking information, and ray mappings. Not given in the sources how it differs from sibling structures or its specific performance characteristics [G].

### Ray and Bounding Box Structures
Core geometric primitives used for ray tracing and scene representation: Ray (origin, direction, depth, time), DifferentialRay (extends Ray with perturbation origins/directions), and BBox (min/max points) [S4, unofficial]. The Ray layout is 44 bytes: `ori` (12 bytes), `dir` (24 bytes), `depth` (4 bytes), `time` (4 bytes) [S4, unofficial]. BBox is initialized to `{INFINITY, INFINITY, INFINITY}` and `{-INFINITY, -INFINITY, -INFINITY}` [S4, unofficial].

### Octree Ray Structure
The `FOctreeRay` struct contains six float members: `Tx0, Tx1, Ty0, Ty1, Tz0, Tz1` [S5, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
Not given in the sources.

**When to use it and when not:**
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Forceflow/cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S2] kuvsamja/lidar-sphere-tracing, https://github.com/kuvsamja/lidar-sphere-tracing, fetched 2026-10-26 (unofficial)
[S3] GitHub - yuehaowang/volume_renderer: CUDA-based interactive volume ..., https://github.com/yuehaowang/volume_renderer, fetched 2026-10-29 (unofficial)
[S4] Throbbing/SVODemo, https://github.com/Throbbing/SVODemo, fetched 2026-10-26 (unofficial)
[S5] darbycostello/Nav3D, https://github.com/darbycostello/Nav3D, fetched 2026-10-26 (unofficial)
