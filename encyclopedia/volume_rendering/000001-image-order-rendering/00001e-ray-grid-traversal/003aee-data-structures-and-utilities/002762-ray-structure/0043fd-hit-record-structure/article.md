# Hit Record Structure

Also called: FrontFace Determination, Hit Data Structure, Hit Record & Face Normal Orientation, HitRecord, Ray Hit Data Structure, RayHit

## Overview
The Hit Record Structure is a data container used in ray tracing and volume rendering to store the geometric and material properties of a ray-surface intersection [S2, unofficial][S3, unofficial][S4, unofficial]. It solves the problem of passing intersection context (position, normal, distance, and material identity) from the traversal phase to the shading phase [S2, unofficial][S3, unofficial]. It is distinguished from sibling structures like [Ray Bundle](2179-ray-bundle.md) or [RayBatch container](4187-raybatch-container.md) by focusing on a single intersection event rather than batched ray state, and from [Plücker Ray Embedding](5132-pl-cker-ray-embedding.md) by storing the resulting hit point rather than the ray's projective coordinates [G].

## How it works
The structure aggregates the result of a ray-object intersection test [S2, unofficial][S3, unofficial]. Its primary computational responsibility, beyond storage, is the orientation of the surface normal to ensure consistent shading regardless of which side of the surface the ray originates from [S2, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Input:** A ray (origin, direction), a geometric surface definition, and an outward-pointing geometric normal $N_{\text{out}}$ [S2, unofficial][S3, unofficial].
*   **Output:** A populated Hit Record containing the hit point, the oriented normal, the distance along the ray, and material or attribute references [S2, unofficial][S3, unofficial][S4, unofficial].

### Data Structures and Layouts
Implementations vary by application domain (voxels, splats, or general primitives) [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].

**Layout A: General Ray Tracer (Go/Rust style)** [S3, unofficial].
*   `P`: Vector (hit point).
*   `Normal`: Vector (oriented surface normal).
*   `T`: `float64` (distance from ray origin to hit point).
*   `FrontFace`: `bool` (true if the ray hit the front face).
*   `Mat`: Material reference.

**Layout B: Voxel/Octree Traversal (C++/Unity style)** [S1, unofficial].
*   `Color`: `RGBA` (color data).
*   `voxelObjPos`: `Vector3` (position in voxel object space).
*   `voxelObjSize`: `float` (size of the voxel in object space).
*   `objPos`: `Vector3` (position in object space).
*   `worldPos`: `Vector3` (position in world space).
*   `attributesPtr`: `int` (pointer to attribute data in a `_data` array).
*   `faceNormal`: `Vector3` (normal of the hit face).

**Layout C: Gaussian Splatting (JavaScript/Three.js style)** [S4, unofficial].
*   `origin`: `Vector3` (hit location).
*   `normal`: `Vector3` (surface normal).
*   `distance`: `number` (distance along ray, initialized to 0).
*   `splatIndex`: `number` (index of the splat hit, initialized to 0).

**Layout D: Path Tracing (C++ style)** [S2, unofficial].
*   `point`: `Point3` (hit location).
*   `normal`: `Vector3` (oriented normal).
*   `t`: `double` (distance).
*   `front_face`: `bool` (orientation flag).
*   `material`: `Material*` (pointer to material).
*   `transmittance`: `double` (initialized to 1.0).
*   `is_transmission`: `bool` (flag for transmission materials).

### Normal Orientation Algorithm
The core logic of the Hit Record is determining the "front face" to ensure the normal points against the ray direction for correct lighting calculations [S2, unofficial][S3, unofficial].

**Formula:**
$$
N = \begin{cases} 
N_{\text{out}} & \text{if } N_{\text{out}} \cdot D < 0 \\
-N_{\text{out}} & \text{otherwise}
\end{cases}
$$

Where:
*   $N$ is the oriented normal stored in the record [S3, unofficial].
*   $N_{\text{out}}$ is the geometric outward normal provided by the intersection test [S3, unofficial].
*   $D$ is the ray direction vector [S3, unofficial].

**Steps:**
1.  Compute the dot product of the ray direction $D$ and the outward normal $N_{\text{out}}$ [S2, unofficial][S3, unofficial].
2.  If $D \cdot N_{\text{out}} < 0$, the ray is hitting the front face [S3, unofficial]. Set `front_face = true` and $N = N_{\text{out}}$ [S2, unofficial][S3, unofficial].
3.  Otherwise, the ray is hitting the back face [S3, unofficial]. Set `front_face = false` and $N = -N_{\text{out}}$ [S2, unofficial][S3, unofficial].

### Pseudocode
The following implementation combines the general logic from [S2, unofficial][S3, unofficial] and [S4, unofficial] into a single Python-like class.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z

    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

    def copy(self, other):
        self.x = other.x
        self.y = other.y
        self.z = other.z

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction

class HitRecord:
    def __init__(self):
        # Layout D fields (Path Tracing) [S2, unofficial]
        self.point = Vector3()
        self.normal = Vector3()
        self.t = 0.0
        self.front_face = False
        self.material = None
        self.transmittance = 1.0
        self.is_transmission = False
        # Layout C fields (Gaussian Splatting) [S4, unofficial]
        self.origin_hit = Vector3()
        self.distance = 0.0
        self.splat_index = 0
        # Layout B fields (Voxel/Octree) [S1, unofficial]
        self.attributes_ptr = 0
        self.color = None
        # Layout A fields (General) [S3, unofficial]
        self.front_face_flag = False

    def set_face_normal(self, ray, outward_normal):
        """
        Determines front face and orients the normal.
        Based on [S2, unofficial][S3, unofficial].
        """
        self.front_face = ray.direction.dot(outward_normal) < 0
        if self.front_face:
            self.normal.copy(outward_normal)
        else:
            self.normal.x = -outward_normal.x
            self.normal.y = -outward_normal.y
            self.normal.z = -outward_normal.z

    def set(self, origin, normal, distance, splat_index=0, attributes_ptr=0, color=None):
        """
        Updates the Hit instance with new values.
        Based on [S4, unofficial].
        """
        self.origin_hit.copy(origin)
        self.point.copy(origin)
        self.normal.copy(normal)
        self.distance = distance
        self.t = distance
        self.splat_index = splat_index
        self.attributes_ptr = attributes_ptr
        self.color = color

    def clone(self):
        """
        Creates a new Hit instance and copies all fields.
        Based on [S4, unofficial].
        """
        hit_clone = HitRecord()
        hit_clone.origin_hit.copy(self.origin_hit)
        hit_clone.point.copy(self.point)
        hit_clone.normal.copy(self.normal)
        hit_clone.distance = self.distance
        hit_clone.t = self.t
        hit_clone.front_face = self.front_face
        hit_clone.front_face_flag = self.front_face_flag
        hit_clone.splat_index = self.splat_index
        hit_clone.attributes_ptr = self.attributes_ptr
        hit_clone.color = self.color
        hit_clone.material = self.material
        hit_clone.transmittance = self.transmittance
        hit_clone.is_transmission = self.is_transmission
        return hit_clone
```

### Parameters and Edge Cases
*   **Shadow Ray Bias:** When extracting points for shadow rays, a bias is often added to prevent self-intersection [S6, unofficial]. The position is calculated as $P = O + tD + \epsilon N$, where $\epsilon$ is `SHADOWRAYBIAS` [S6, unofficial].
*   **No Hit:** If no intersection occurs, the record is typically marked with a sentinel value (e.g., `id == ~0x0u`) and the mask is set to 0 [S6, unofficial].
*   **Precision:** The distance $t$ is typically stored as `double` or `float64` to maintain precision over long rays [S3, unofficial].

## Subtopics

### Sentinel-Based Shading Dispatch
A variant used in voxel raytracing where the Hit Record (or associated ray state) uses sentinel values in the voxel data to determine shading behavior [S5, unofficial]. It routes shading evaluation based on specific bit flags: `0x40000000` (bit 30) dispatches to dielectric or opaque sphere shaders; `0x20000000` (bit 29) handles direct lighting and IBL for TLAS instances; and `0x80000000` (bit 31) or other nonzero values dispatch to voxel shading [S5, unofficial]. This avoids branching on material types by encoding them in the traversal data [S5, unofficial]. Each shading function returns a `BounceResult` containing direct lighting contribution, throughput scale factor, and a continuation flag [S5, unofficial]. The iterative trace loop accumulates color and updates throughput across bounces [S5, unofficial].

### Primary Point Extraction
A post-processing step applied to Hit Records to prepare data for shading or rasterization [S6, unofficial]. It iterates through a batch of hits, filtering out non-hits (`id == ~0x0u`), normalizing the stored normals, and applying a shadow ray bias to the position ($P = O + tD + \text{SHADOWRAYBIAS} \cdot N$) [S6, unofficial]. It initializes a valid counter, loops from 0 to `p.raynum-1`, checks for the no-hit sentinel, extracts the distance, direction, unnormalized normal, and shared origin, normalizes the normal, computes the biased position, sets the mask to `~0x0u`, populates the normal and position arrays, increments the valid counter, and returns the valid count [S6, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] xandergos/unity-sparse-voxel-octrees, https://github.com/xandergos/unity-sparse-voxel-octrees, fetched 2026-10-26 (unofficial)
[S2] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S3] hexhowells/GoTracer, https://github.com/hexhowells/GoTracer, fetched 2026-10-26 (unofficial)
[S4] mkkellogg/GaussianSplats3D, https://github.com/mkkellogg/GaussianSplats3D, fetched 2026-10-27 (unofficial)
[S5] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S6] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
