# Voxel Ray Traversal (AABB-optimized)

Also called: Fast Voxel Traversal, VoxelRay3Iterator

## Overview
An iterator that traverses a 3D voxel volume along a ray, returning hits for voxels contained within the volume [S1, unofficial]. It uses an Axis-Aligned Bounding Box (AABB) test to quickly reject rays that do not intersect the volume before performing the voxel traversal [S1, unofficial]. It builds on [Sparse Voxel Traversal](1525-sparse-voxel-traversal.md) by optimizing the entry phase with a bounding box check and using a standard DDA stepping algorithm for the interior [G].

## How it works
**Inputs and Outputs:**
- **Input:** A ray defined by origin $p$, direction $d$ (normalized), and length $L$. A volume defined by size $V$ and a containment function `contains_point` [S1, unofficial].
- **Output:** An iterator yielding `Ray3hit` structs containing distance $t$, voxel index $i$, and optional normal $n$ [S1, unofficial].

**Data Structures:**
- `Ray3hit`: Struct with fields `distance` (f32), `voxel` (IVec3), `normal` (Option<IVec3>) [S1, unofficial].
- Iterator State:
  - `volume`: BoundingVolume3 (size, containment logic) [S1, unofficial].
  - `max_d`: f32, maximum travel distance [S1, unofficial].
  - `i`: IVec3, current voxel index [S1, unofficial].
  - `step`: IVec3, stepping direction per axis ($\pm 1$ or $0$) [S1, unofficial].
  - `delta`: Vec3, distance to cross one voxel in each axis [S1, unofficial].
  - `t_max`: Vec3, distance to next voxel boundary in each axis [S1, unofficial].
  - `t`: f32, current traveled distance [S1, unofficial].
  - `norm`: Option<IVec3>, normal of the last crossed face [S1, unofficial].
  - `done`: bool, iteration complete flag [S1, unofficial].

**Algorithm Steps:**

1. **Initialization:**
   - Normalize ray direction: $d = \text{normalize}(ray.direction)$ [S1, unofficial].
   - Initialize $t = 0.0$ [S1, unofficial].
   - Check if the floor of the current position $p$ is inside the volume: `if !volume.contains_point(p.floor().as_ivec3())` [S1, unofficial].
     - If outside, perform an AABB test against the chunk bounds using `test_aabb_of_chunk(volume, p, d, ray.length)` [S1, unofficial].
     - If the AABB test fails (returns `None`), return a done iterator (`done = true`) [S1, unofficial].
     - If it succeeds, unwrap the intersection point $aabb$ [S1, unofficial].
     - Back the origin $p$ off by at least 1 voxel: $p = aabb - d \times 2.0$ [S1, unofficial].
     - Update traveled distance: $t += (p - aabb).length() - 2.0$ [S1, unofficial].

2. **Calculate `max_d`:**
   - The maximum distance the ray can travel is the minimum of the ray's specified length and the current distance $t$ plus the corner-to-corner length of the volume plus a safety margin [S1, unofficial].
   - $$ \text{max\_d} = \min\left(\text{ray.length}, t + \|V\| + 2.0\right) $$ [S1, unofficial].
   - Where $\|V\|$ is the Euclidean length of the volume size vector [S1, unofficial].

3. **Calculate starting voxel `i`:**
   - $$ i = \lfloor p \rfloor $$
   - Converted to `IVec3` [S1, unofficial].

4. **Calculate step direction `step`:**
   - $$ \text{step} = \text{signum}(d) $$
   - Converted to `IVec3`. Each component is $1$, $-1$, or $0$ [S1, unofficial].

5. **Calculate `delta`:**
   - The distance along the ray to travel to cross one voxel in each axis [S1, unofficial].
   - For each axis $k \in \{x, y, z\}$:
     $$ \text{delta}_k = \begin{cases} \infty & \text{if } |d_k| < \epsilon \\ \frac{1.0}{|d_k|} & \text{otherwise} \end{cases} $$
   - Where $\epsilon$ is `f32::EPSILON` [S1, unofficial].

6. **Calculate `dist`:**
   - The distance from the current position $p$ to the next voxel boundary in each axis [S1, unofficial].
   - For each axis $k$:
     $$ \text{dist}_k = \begin{cases} i_k + 1.0 - p_k & \text{if } \text{step}_k > 0 \\ p_k - i_k & \text{if } \text{step}_k \le 0 \end{cases} $$ [S1, unofficial].

7. **Calculate `t_max`:**
   - The distance along the ray to the nearest voxel boundary in each axis [S1, unofficial].
   - For each axis $k$:
     $$ \text{t\_max}_k = \begin{cases} \text{delta}_k \times \text{dist}_k & \text{if } \text{delta}_k < \infty \\ \infty & \text{otherwise} \end{cases} $$ [S1, unofficial].

8. **Iteration Loop:**
   - While $t \le \text{max\_d}$:
     - Check if the current voxel $i$ is within the volume using `volume.contains_point(i)` [S1, unofficial].
     - If so, create a `Ray3hit` with distance $t$, voxel $i$, and normal (if available from `norm`) [S1, unofficial].
     - **Select Axis:** Find the axis with the smallest `t_max` [S1, unofficial].
       - Compare `t_max.x`, `t_max.y`, and `t_max.z` [S1, unofficial].
       - Update the voxel index $i$ along that axis by adding `step[axis]` [S1, unofficial].
       - Update $t$ to `t_max[axis]`.
       - Update `t_max[axis]` by adding `delta[axis]` [S1, unofficial].
       - Set the normal `norm` to the negative of the step direction for that axis (e.g., if x-axis, `norm = (-step.x, 0, 0)`) [S1, unofficial].
     - **Return Hit:** If a hit was found in the current voxel (`hit.is_some()`), return it immediately [S1, unofficial].
     - If the loop finishes without finding a hit, set `done = true` and return `None` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import Optional, Tuple

class Vec3:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

    def length(self) -> float:
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

    def normalize(self) -> 'Vec3':
        l = self.length()
        if l == 0: return Vec3(0, 0, 0)
        return Vec3(self.x/l, self.y/l, self.z/l)

    def signum(self) -> 'Vec3':
        return Vec3(
            1.0 if self.x > 0 else (-1.0 if self.x < 0 else 0.0),
            1.0 if self.y > 0 else (-1.0 if self.y < 0 else 0.0),
            1.0 if self.z > 0 else (-1.0 if self.z < 0 else 0.0)
        )

class IVec3:
    def __init__(self, x: int, y: int, z: int):
        self.x = x
        self.y = y
        self.z = z

    @staticmethod
    def floor(p: Vec3) -> 'IVec3':
        return IVec3(math.floor(p.x), math.floor(p.y), math.floor(p.z))

class Ray3hit:
    def __init__(self, distance: float, voxel: IVec3, normal: Optional[IVec3]):
        self.distance = distance
        self.voxel = voxel
        self.normal = normal

def test_aabb_of_chunk(volume_size: Vec3, ray_origin: Vec3, ray_direction: Vec3, ray_length: float) -> Optional[Vec3]:
    # AABB defined by min (0,0,0) and max (volume_size)
    min_pt = Vec3(0.0, 0.0, 0.0)
    max_pt = volume_size
    
    # Calculate t for each axis
    t_vals = [0.0, 0.0, 0.0]
    t_vals[0] = (min_pt.x - ray_origin.x) / ray_direction.x if ray_direction.x > 0.0 else (max_pt.x - ray_origin.x) / ray_direction.x
    t_vals[1] = (min_pt.y - ray_origin.y) / ray_direction.y if ray_direction.y > 0.0 else (max_pt.y - ray_origin.y) / ray_direction.y
    t_vals[2] = (min_pt.z - ray_origin.z) / ray_direction.z if ray_direction.z > 0.0 else (max_pt.z - ray_origin.z) / ray_direction.z
            
    # Find axis mi using nested comparisons
    if t_vals[0] > t_vals[1]:
        if t_vals[0] > t_vals[2]:
            mi = 0
        else:
            mi = 2
    else:
        if t_vals[1] > t_vals[2]:
            mi = 1
        else:
            mi = 2
            
    if t_vals[mi] >= 0.0 and t_vals[mi] <= ray_length:
        pt = Vec3(
            ray_origin.x + ray_direction.x * t_vals[mi],
            ray_origin.y + ray_direction.y * t_vals[mi],
            ray_origin.z + ray_direction.z * t_vals[mi]
        )
        # Check if the other two dimensions of pt are within [min, max]
        o1 = (mi + 1) % 3
        o2 = (mi + 2) % 3
        if min_pt.x <= pt.x <= max_pt.x and min_pt.y <= pt.y <= max_pt.y and min_pt.z <= pt.z <= max_pt.z:
            return pt
            
    return None

class VoxelRay3Iterator:
    def __init__(self, ray_origin: Vec3, ray_direction: Vec3, ray_length: float, volume_size: Vec3, contains_point):
        self.volume_size = volume_size
        self.contains_point = contains_point
        
        d = ray_direction.normalize()
        p = ray_origin
        t = 0.0
        
        # Check if initial point is inside volume
        if not contains_point(IVec3.floor(p)):
            # AABB test
            aabb = test_aabb_of_chunk(volume_size, p, d, ray_length)
            if aabb is None:
                self.done = True
                return
            
            aabb_pt = aabb
            # Back the hit off at least 1 voxel
            p = Vec3(aabb_pt.x - d.x * 2.0, aabb_pt.y - d.y * 2.0, aabb_pt.z - d.z * 2.0)
            t += (p - aabb_pt).length() - 2.0
            
        # Max distance
        max_d = min(ray_length, t + volume_size.length() + 2.0)
        
        # Starting voxel
        i = IVec3.floor(p)
        
        # Step direction
        step_f = d.signum()
        step = IVec3(int(step_f.x), int(step_f.y), int(step_f.z))
        
        # Delta
        EPSILON = 1e-7
        delta = Vec3(
            float('inf') if abs(d.x) < EPSILON else 1.0 / abs(d.x),
            float('inf') if abs(d.y) < EPSILON else 1.0 / abs(d.y),
            float('inf') if abs(d.z) < EPSILON else 1.0 / abs(d.z)
        )
        
        # Dist
        dist = Vec3(
            (i.x + 1.0 - p.x) if step.x > 0 else (p.x - i.x),
            (i.y + 1.0 - p.y) if step.y > 0 else (p.y - i.y),
            (i.z + 1.0 - p.z) if step.z > 0 else (p.z - i.z)
        )
        
        # T_max
        t_max = Vec3(
            delta.x * dist.x if delta.x < float('inf') else float('inf'),
            delta.y * dist.y if delta.y < float('inf') else float('inf'),
            delta.z * dist.z if delta.z < float('inf') else float('inf')
        )
        
        self.i = i
        self.step = step
        self.delta = delta
        self.t_max = t_max
        self.t = t
        self.norm = None
        self.max_d = max_d
        self.done = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.done:
            raise StopIteration
        
        while self.t <= self.max_d:
            hit = None
            if self.contains_point(self.i):
                hit = Ray3hit(self.t, self.i, self.norm)
            
            # Select smallest t_max
            if self.t_max.x < self.t_max.y:
                if self.t_max.x < self.t_max.z:
                    self.i.x += self.step.x
                    self.t = self.t_max.x
                    self.t_max.x += self.delta.x
                    self.norm = IVec3(-self.step.x, 0, 0)
                else:
                    self.i.z += self.step.z
                    self.t = self.t_max.z
                    self.t_max.z += self.delta.z
                    self.norm = IVec3(0, 0, -self.step.z)
            else:
                if self.t_max.y < self.t_max.z:
                    self.i.y += self.step.y
                    self.t = self.t_max.y
                    self.t_max.y += self.delta.y
                    self.norm = IVec3(0, -self.step.y, 0)
                else:
                    self.i.z += self.step.z
                    self.t = self.t_max.z
                    self.t_max.z += self.delta.z
                    self.norm = IVec3(0, 0, -self.step.z)
            
            if hit is not None:
                return hit
        
        self.done = True
        raise StopIteration
```

## Subtopics

### Ray-AABB Intersection & Voxel Stepping
Computes the entry point and stepping direction of a ray inside an axis-aligned volume bounding box, returning a truncated line in voxel space for volume traversal [S2, unofficial]. It calculates the ray/AABB intersection, converts coordinates to voxel space, and computes the start point and delta for stepping [S2, unofficial]. It uses `distance(...) + 1` for steps, which may overshoot the exact entry voxel by one unit but guarantees coverage of the traversal start [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels intersected by the ray. The AABB test is $O(1)$ [G].
- **Memory Complexity:** $O(1)$ auxiliary space for the iterator state [G].
- **Strengths:** Fast rejection of non-intersecting rays via AABB test. Efficient stepping using DDA. Handles axis-aligned rays correctly via infinity delta [S1, unofficial].
- **Limitations:** Requires a volume containment check for each voxel. Precision issues may arise with very small voxels or long rays if not handled carefully (though epsilon check mitigates division by zero) [S1, unofficial].
- **When to use:** When traversing sparse voxel grids where many rays do not intersect the volume, or when the volume is axis-aligned and simple bounding box tests are sufficient [G].
- **When not to use:** For highly irregular or non-axis-aligned volumes where AABB tests are too loose, or when hierarchical traversal (e.g., Octree) is needed to skip large empty regions [G].

## Background
Not given in the sources.

## Sources
[S1] AThilenius/fast-voxel-traversal-rs, https://github.com/AThilenius/fast-voxel-traversal-rs, fetched 2026-10-24 (unofficial)
[S2] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
