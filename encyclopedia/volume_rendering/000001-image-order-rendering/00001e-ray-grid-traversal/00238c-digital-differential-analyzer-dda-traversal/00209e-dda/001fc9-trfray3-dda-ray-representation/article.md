# TRFRay3 (DDA Ray Representation)

Also called: Digital Differential Analyzer Traversal, DDA Ray Marching, Ray Marching with DDA, Digital Differential Analyzer raymarching, DDA Raycasting with zero-direction handling

## Overview
TRFRay3 is a data structure and traversal algorithm for performing Digital Differential Analyzer (DDA) ray marching through a voxel grid [S4, unofficial]. It solves the problem of efficiently determining which voxels a ray intersects by stepping through adjacent grid cells in image order [S2, unofficial]. It sets itself apart from its siblings by encapsulating the ray state (origin, direction, precomputed inverses, and signs) into a contiguous, SIMD-friendly structure that enables division-free traversal loops [S4, unofficial]. It utilizes an Origin-Inverse Direction (OOD) formulation to simplify the intersection logic [S4, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{O}$, ray direction $\mathbf{D}$ (assumed non-zero), and voxel grid dimensions [S2, unofficial].
**Outputs:** Sequence of voxel coordinates $(x, y, z)$ visited by the ray, or a hit/miss result [S2, unofficial].

**Data Structures:**
The core structure `TRFRay3<T>` contains five 3-component vectors, laid out contiguously in memory to support SIMD vectorization [S4, unofficial]:
1. `kOrigin`: The ray origin $\mathbf{O} = (O_x, O_y, O_z)$.
2. `kDirection`: The ray direction $\mathbf{D} = (D_x, D_y, D_z)$.
3. `kInvDirection`: The component-wise reciprocal $\mathbf{I} = (1/D_x, 1/D_y, 1/D_z)$.
4. `kOod`: The Origin-Inverse Direction vector, computed as $\mathbf{O} \odot \mathbf{I}$ (component-wise product) [S4, unofficial].
5. `kSigns`: The component-wise sign of the direction $\mathbf{S} = (\text{sign}(D_x), \text{sign}(D_y), \text{sign}(D_z))$ [S4, unofficial].

**Initialization:**
1. **Validation:** If any component of $\mathbf{D}$ is zero, the implementation must handle it [S2, unofficial]. Standard DDA assumes non-zero directions; division by zero in `kInvDirection` is prevented by requiring floating-point types and enforcing non-zero directions via static assertions [S4, unofficial]. If a component is zero, `kSigns` for that component is 0, and `kInvDirection` is undefined or handled via special casing (e.g., setting `tDelta` to infinity) [S2, unofficial].
2. **Precomputation:**
   * Compute `kInvDirection`: $I_i = 1/D_i$ for $i \in \{x, y, z\}$ [S4, unofficial].
   * Compute `kOod`: $OOD_i = O_i \times I_i$ [S4, unofficial].
   * Compute `kSigns`: $S_i = 1$ if $D_i \ge 0$, else $-1$ [S4, unofficial].

**Traversal Loop:**
The traversal advances the ray through the voxel grid [S2, unofficial]. Two common formulations exist in the sources: the OOD-based integer step method and the explicit `tMax`/`tDelta` method [S1, unofficial][S3, unofficial].

**Method A: OOD / Integer Step Formulation (TRFRay3 specific)**
This method uses the precomputed `kOod` and `kSigns` to determine the next voxel without division in the loop [S4, unofficial].
1. **Initial Voxel:** Calculate the starting voxel coordinates: $V_i = \lfloor O_i \rfloor$ [S3, unofficial].
2. **Distance Parameters:**
   * `deltaDist`: $|I_i|$ (absolute value of inverse direction) [S3, unofficial].
   * `rayStep`: $S_i$ (sign of direction) [S3, unofficial].
   * `sideDist`: The distance to the next voxel boundary along each axis.
     $$ \text{sideDist}_i = (S_i \times (V_i - O_i) + (S_i \times 0.5) + 0.5) \times \text{deltaDist}_i $$
     [S3, unofficial]
3. **Iteration:**
   For each step:
   a. Determine the axis to advance. Find the minimum `sideDist`.
      $$ \text{mask}_i = (\text{sideDist}_i \le \min(\text{sideDist}_{j}, \text{sideDist}_{k})) \quad \text{for } i \neq j \neq k $$
      [S3, unofficial]
   b. Update `sideDist`: $\text{sideDist} \leftarrow \text{sideDist} + \text{mask} \odot \text{deltaDist}$ [S3, unofficial].
   c. Update voxel position: $V \leftarrow V + \text{mask} \odot \text{rayStep}$ [S3, unofficial].
   d. Compute normal (optional, for shading): $\mathbf{N} = -\text{mask} \odot \text{rayStep}$ [S3, unofficial].

**Method B: Explicit tMax / tDelta Formulation (General DDA)**
This method calculates distances to the next voxel boundary explicitly [S1, unofficial][S2, unofficial].
1. **Initialization:**
   * $V_i = \lfloor O_i \rfloor$ [S1, unofficial].
   * $tDelta_i = |1/D_i|$ [G].
   * $tMax_i$: Distance to the first voxel boundary.
     $$ tMax_i = \begin{cases} (V_i + 1 - O_i) \times tDelta_i & \text{if } D_i > 0 \\ (O_i - V_i) \times tDelta_i & \text{if } D_i < 0 \end{cases} $$
     [S2, unofficial]
   * $step_i = S_i$ [S1, unofficial].
2. **Iteration:**
   a. Find axis $k$ with minimum $tMax_k$.
   b. Advance ray: $t \leftarrow tMax_k$.
   c. Update voxel: $V_k \leftarrow V_k + step_k$.
   d. Update $tMax_k$: $tMax_k \leftarrow tMax_k + tDelta_k$.
   e. Repeat until hit or out of bounds.

**Edge Cases and Pitfalls:**
* **Zero Direction Components:** If $D_i = 0$, `sign(D_i)` is 0. The voxel coordinate $V_i$ never changes. If `tDelta` and `tMax` are finite, this axis might be selected as the minimum, causing the ray to advance $t$ without moving in grid space, leading to infinite loops or incorrect normals [S2, unofficial]. **Fix:** Set $tDelta_i = \infty$ and $tMax_i = \infty$ (and $step_i = 0$) for zero-direction components so they never win the minimum comparison [S2, unofficial].
* **Precision:** The structure requires floating-point types to avoid division by zero issues in `kInvDirection` [S4, unofficial].
* **Toroidal Wrapping:** In some implementations (e.g., voxelG), voxel coordinates are wrapped using modulo arithmetic to handle toroidal world bounds [S1, unofficial].

**Pseudocode (Method A - OOD):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar): return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __rmul__(self, scalar): return self.__mul__(scalar)
    def __abs__(self): return Vec3(abs(self.x), abs(self.y), abs(self.z))
    def floor(self): return Vec3(math.floor(self.x), math.floor(self.y), math.floor(self.z))
    def vec3_min(self, other): return Vec3(min(self.x, other.x), min(self.y, other.y), min(self.z, other.z))
    def less_than_equal(self, other): return Vec3(1 if self.x <= other.x else 0, 1 if self.y <= other.y else 0, 1 if self.z <= other.z else 0)

def initialize_trfray3(origin, direction):
    # Validate direction components are non-zero to avoid division by zero [S4, unofficial]
    if direction.x == 0 or direction.y == 0 or direction.z == 0:
        raise ValueError("Zero direction components require special handling (e.g., tDelta=inf) [S2, unofficial]")
    inv_dir = Vec3(1.0 / direction.x, 1.0 / direction.y, 1.0 / direction.z)
    signs = Vec3(1.0 if direction.x >= 0 else -1.0,
                 1.0 if direction.y >= 0 else -1.0,
                 1.0 if direction.z >= 0 else -1.0)
    ood = Vec3(origin.x * inv_dir.x, origin.y * inv_dir.y, origin.z * inv_dir.z)
    return {"origin": origin, "direction": direction, "inv_dir": inv_dir, "ood": ood, "signs": signs}

def traverse_trfray3(ray, max_steps):
    pos = ray["origin"].floor()
    delta_dist = abs(ray["inv_dir"])
    ray_step = ray["signs"]
    # sideDist_i = (sign_i * (pos_i - origin_i) + sign_i * 0.5 + 0.5) * deltaDist_i [S3, unofficial]
    side_dist = Vec3(
        ray_step.x * (pos.x - ray["origin"].x) + ray_step.x * 0.5 + 0.5,
        ray_step.y * (pos.y - ray["origin"].y) + ray_step.y * 0.5 + 0.5,
        ray_step.z * (pos.z - ray["origin"].z) + ray_step.z * 0.5 + 0.5
    ) * delta_dist

    visited = []
    for _ in range(max_steps):
        visited.append(pos)
        # mask = lessThanEqual(sideDist.xyz, min(sideDist.yzx, sideDist.zxy)) [S3, unofficial]
        min_yzx = Vec3(min(side_dist.y, side_dist.z), min(side_dist.z, side_dist.x), min(side_dist.x, side_dist.y))
        min_zxy = Vec3(min(side_dist.z, side_dist.x), min(side_dist.x, side_dist.y), min(side_dist.y, side_dist.z))
        min_side = side_dist.vec3_min(min_yzx).vec3_min(min_zxy)
        mask = side_dist.less_than_equal(min_side)

        side_dist = side_dist + mask * delta_dist
        pos = pos + mask * ray_step
        # Check bounds or hit condition here [G]
    return visited
```

## Subtopics

### [Hierarchical DDA](12757-hierarchical-dda.md)
Hierarchical DDA traverses a 3-level occupancy-bit pyramid (chunk → tile → brick) to skip empty space during ray marching. It solves the performance bottleneck of standard DDA, which visits every voxel and is slow in open space. It sets itself apart from standard DDA by allowing large spaces to be skipped via hierarchy descent, and from pure voxel marching by maintaining a hierarchical structure that enables large-step traversal.

### DDA Raycasting Lighting
This is a minor variant referring to the application of lighting calculations after the GPU raycaster is functional [S5, unofficial]. It does not change the traversal algorithm but focuses on shading effects post-traversal [S5, unofficial].

## Operating characteristics
* **Time Complexity:** $O(N)$ where $N$ is the number of voxels intersected by the ray [G]. In sparse scenes with hierarchy, performance improves by skipping empty space [S5, unofficial].
* **Memory Complexity:** $O(1)$ auxiliary space for the ray state structure `TRFRay3` [S4, unofficial].
* **Performance:** The contiguous memory layout of `TRFRay3` enables SIMD vectorization, improving throughput on modern CPUs and GPUs [S4, unofficial]. Without hierarchy, it is slow in open space compared to hierarchical variants [S5, unofficial].
* **Strengths:** Simple implementation, low memory overhead, deterministic, suitable for hardware ray tracing cores when combined with acceleration structures [S1, unofficial].
* **Limitations:** Visits every voxel in the path, making it inefficient for large empty volumes unless combined with a hierarchy [S5, unofficial]. Sensitive to zero-direction components if not handled [S2, unofficial].

## Background
TRFRay3 originates from the RFMath library, part of the Voxelizer project [S4, unofficial]. It is designed for efficient ray-voxel intersection testing in 3D graphics applications. The OOD (Origin-Inverse Direction) formulation is a common optimization in DDA ray marching to avoid division in the inner loop [S4, unofficial]. The method is used in experimental graphics engines like voxelG for hardware ray tracing paths [S1, unofficial] and in educational projects like VoxelArchitect for DDA raymarching [S2, unofficial].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S2] Voxelarchitect day 226, https://github.com/Shubham-cyber-prog/100-Days-Of-Web-Development-ECWoC26/pull/1699, fetched 2026-10-25 (unofficial)
[S3] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
[S4] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
[S5] Voxel Rendering Techniques - Breck Massey, https://breckmassey.com/project?id=voxelRenderingTechniques, fetched 2026-10-25 (unofficial)
