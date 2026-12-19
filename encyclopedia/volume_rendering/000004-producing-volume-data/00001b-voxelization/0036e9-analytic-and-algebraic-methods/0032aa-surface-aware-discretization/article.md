# Surface-Aware Discretization

Also called: Mesh-intersection voxelization, Surface-aware voxelization, sub-region accumulation

## Overview
Surface-aware discretization is a voxelization technique that incorporates target geometry directly into the optimization process by splitting each voxel into inside and outside sub-regions based on intersection with a target mesh, rather than assuming the voxel is fully filled or empty [S2]. This mitigates resolution-related artifacts in tomographic volumetric additive manufacturing (TVAM) prints, allowing for high-fidelity results at low resolutions where binary discretization fails [S1, unofficial][S2]. Unlike [Signed Distance Field Voxelization](3849-signed-distance-field-voxelization.md) which approximates geometry via distance fields, or [Analytic Voxelization](10493-analytic-voxelization.md) which may use closed-form volume integrals, this method estimates the fractional volume of each sub-region via Monte Carlo ray sampling while avoiding expensive ray-triangle intersections against high-resolution reference geometry during the optimization loop [S2].

## How it works
**Inputs:**
- Target geometry: A triangle mesh $M$ representing the desired object [S2].
- Grid resolution: $R = (R_x, R_y, R_z)$ defining the voxel grid [S1, unofficial].
- Voxel size: $v_{size}$ (derived from scene bounds and resolution) [S1, unofficial].
- Sample count: $N_{samples}$, number of Monte Carlo samples per voxel (default $2^{14}$) [S1, unofficial].

**Outputs:**
- Two scalar fields per voxel $j$:
  - $A_j^\bullet$: Absorption value for the sub-region inside the target mesh ($V_j^\bullet$) [S2].
  - $A_j^\circ$: Absorption value for the sub-region outside the target mesh ($V_j^\circ$) [S2].
- Weight factors:
  - $w_j^\bullet = \text{vol}(V_j^\bullet) / \text{vol}(V_j)$ [S2].
  - $w_j^\circ = \text{vol}(V_j^\circ) / \text{vol}(V_j)$ [S2].

**Data Structures:**
- `voxel`: A 3D tensor of shape $(R_x, R_y, R_z)$ containing integer coordinates or indices [S1, unofficial].
- `count_in`: A 1D tensor of shape $(R_x R_y R_z)$ initialized to zeros, storing the number of ray samples indicating the ray origin was inside the mesh [S1, unofficial].
- `count_out`: A 1D tensor of shape $(R_x R_y R_z)$ initialized to zeros, storing the number of ray samples indicating the ray origin was outside the mesh [S1, unofficial].
- `volumes`: A 1D tensor of shape $(2 \cdot R_x R_y R_z)$ storing the final fractional volumes. Index $2j$ stores $w_j^\bullet$ and $2j+1$ stores $w_j^\circ$ [S1, unofficial].

**Steps:**
1. **Initialization**:
   - Create a `target_scene` containing only the target mesh $M$ [S1, unofficial].
   - Generate voxel coordinates using a meshgrid: $x \in [0, R_x), y \in [0, R_y), z \in [0, R_z)$ [S1, unofficial].
   - Initialize `count_in` and `count_out` to zero tensors of size $R_x R_y R_z$ [S1, unofficial].
   - Initialize an independent random sampler with a fixed seed (e.g., 0) and total size $R_x R_y R_z$ [S1, unofficial].
   - Set active mask `active` to all true [S1, unofficial].
   - Set iteration counter $d = 0$ [S1, unofficial].

2. **Monte Carlo Estimation Loop**:
   - While `active` is true and $d < N_{samples}$:
     - Generate a random offset $\delta = (\delta_x, \delta_y, \delta_z)$ where each component is drawn from a uniform distribution $[0, 1)$ [S1, unofficial].
     - Compute the ray origin $p$ for each voxel $j$:
       $$ p = B_{min} + v_{size} \cdot (voxel_j + \delta) $$
       where $B_{min}$ is the bounding box minimum of the target mesh [S1, unofficial].
     - Generate a random direction $d_{ray}$ uniformly distributed over the unit sphere [S1, unofficial].
     - Construct a ray $r = (p, d_{ray})$ [S1, unofficial].
     - Check if $p$ is within the bounding box of the target mesh $M$. If not, mark the sample as inactive for this voxel [S1, unofficial].
     - Perform ray intersection against $M$ in `target_scene` [S1, unofficial].
     - Determine if the ray origin is inside the mesh:
       - If the intersection is valid (`si.is_valid()`), the hit shape is the target mesh (`si.shape == M`), and the dot product of the ray direction and surface normal is positive (`dr.dot(ray.d, si.n) > 0`), then the point is considered inside [S1, unofficial].
       - Increment `count_in[j]` if inside, otherwise increment `count_out[j]` [S1, unofficial].
     - Update `active` mask: `active &= (d < N_samples)` [S1, unofficial].
     - Increment $d$ [S1, unofficial].

3. **Result Aggregation**:
   - Compute the volume of a single voxel: $V_{voxel} = \text{prod}(v_{size})$ [S1, unofficial].
   - For each voxel $j$:
     - Calculate fractional volume inside: $w_j^\bullet = \frac{\text{count\_in}[j] \cdot V_{voxel}}{N_{samples}}$ [S1, unofficial].
     - Calculate fractional volume outside: $w_j^\circ = \frac{\text{count\_out}[j] \cdot V_{voxel}}{N_{samples}}$ [S1, unofficial].
     - Store $w_j^\bullet$ at index $2j$ and $w_j^\circ$ at index $2j+1$ in `volumes` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import drjit as dr
import mitsuba as mi

def surface_aware_discretization(target_mesh, resolution, sample_count=2**14):
    # 1. Initialization
    # Create a scene with only the target mesh
    target_scene = mi.Scene()
    target_shape = mi.Shape(target_mesh)
    target_scene.add(target_shape)
    
    # Bounding box of the target mesh for early rejection and origin calculation
    bbox_min = target_shape.bbox.min
    bbox_max = target_shape.bbox.max
    
    # Compute voxel size from scene bounds and resolution [G]
    bbox_size = bbox_max - bbox_min
    voxel_size = mi.Vector3f(bbox_size.x / resolution.x, 
                             bbox_size.y / resolution.y, 
                             bbox_size.z / resolution.z)
    
    # Generate voxel coordinates
    res = mi.Vector3i(resolution)
    xx = dr.arange(mi.Float, res.x)
    yy = dr.arange(mi.Float, res.y)
    zz = dr.arange(mi.Float, res.z)
    z_idx, y_idx, x_idx = dr.meshgrid(zz, yy, xx, indexing='ij')
    voxel = mi.Point3f(x_idx, y_idx, z_idx)
    
    # Initialize counters
    count_in = dr.zeros(mi.Float, dr.prod(res))
    count_out = dr.zeros(mi.Float, dr.prod(res))
    
    # Initialize sampler
    sampler = mi.Sampler()
    sampler.seed(0, dr.prod(res))
    
    active = dr.full(mi.Bool, True, shape=dr.prod(res))
    d = 0
    
    # 2. Monte Carlo Loop
    while dr.any(active) and d < sample_count:
        # Generate random offset
        offset = mi.Point3f(
            sampler.next_1d(),
            sampler.next_1d(),
            sampler.next_1d()
        )
        
        # Compute ray origin
        pos = bbox_min + voxel_size * (voxel + offset)
        
        # Generate random direction
        ray_dir = mi.warp.square_to_uniform_sphere(sampler.next_2d())
        ray = mi.Ray3f(pos, ray_dir)
        
        # Check if ray origin is inside mesh bounding box
        in_mesh_bbox = dr.all((ray.o > bbox_min) & (ray.o < bbox_max))
        
        # Perform ray intersection
        si = target_scene.ray_intersect(ray, active=active & in_mesh_bbox)
        
        # Determine if inside mesh
        is_inside = si.is_valid() & (si.shape == target_shape) & (dr.dot(ray.d, si.n) > 0)
        
        # Update counters
        count_in = dr.where(is_inside, count_in + 1, count_in)
        count_out = dr.where(~is_inside, count_out + 1, count_out)
        
        # Update active mask
        active &= (d < sample_count)
        d += 1
        
    # 3. Result Aggregation
    voxel_vol = dr.prod(voxel_size)
    
    # Calculate weights
    w_in = count_in * voxel_vol / sample_count
    w_out = count_out * voxel_vol / sample_count
    
    # Scatter results
    volumes = dr.zeros(mi.Float, 2 * dr.prod(res))
    idx = dr.arange(mi.UInt32, dr.prod(res))
    volumes[2 * idx] = w_in
    volumes[2 * idx + 1] = w_out
    
    return volumes, w_in, w_out
```

**Formulas:**
- Fractional volume weights [S2]:
  $$ w_j^\bullet = \frac{\text{vol}(V_j^\bullet)}{\text{vol}(V_j)}, \quad w_j^\circ = \frac{\text{vol}(V_j^\circ)}{\text{vol}(V_j)} $$
- Objective function with thresholded loss [S2]:
  $$ \mathcal{L} = \sum_j w_j^\bullet [\text{ReLU}(A_j^\bullet - 1)^2 + \text{ReLU}(T_U - A_j^\bullet)^2] + w_j^\circ \text{ReLU}(A_j^\circ - T_L)^2 $$
  where $T_U$ and $T_L$ are upper and lower absorption thresholds [S2].

**Parameters:**
- `sample_count`: Number of Monte Carlo samples per voxel. Default value in code is $2^{14}$ [S1, unofficial].
- `path_depth`: Restricted to 3 (ignoring scattering) for the first 5 iterations to reduce gradient noise [S2].

**Edge Cases and Pitfalls:**
- **Precision**: The method relies on ray-triangle intersections. Degenerate triangles or numerical instability in intersection tests can lead to incorrect inside/outside classification [S2].
- **Boundaries**: The ray origin must be checked against the mesh bounding box to avoid unnecessary intersection tests [S1, unofficial].
- **Noise**: The L-BFGS optimizer is sensitive to noisy gradients from Monte Carlo estimation. Restricting path depth initially helps mitigate this [S2].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: At $16^3$ resolution, surface-aware discretization achieves reasonable print quality, whereas binary discretization fails to resemble the target geometry [S2]. It optimizes considerably faster than binary discretization at $512^3$ resolution, which represents the best achievable print quality for binary methods [S2].
- **Strengths**: Recovers detail regardless of resolution; avoids severe artifacts introduced by binarizing target geometry at low resolutions [S2].
- **Limitations**: Computationally more expensive per voxel than simple binary voxelization due to ray tracing [S2]. Sensitive to noisy gradients in early optimization iterations [S2].
- **When to use**: When printing complex geometries at low resolutions or when high fidelity is required without extremely high voxel counts [S2].
- **When not to use**: Not given in the sources.

## Background
Surface-aware discretization was introduced in the context of Tomographic Volumetric Additive Manufacturing (TVAM) by Nicolet et al. in 2024 [S1, unofficial][S2]. It addresses the limitations of prior discretization schemes that binarize geometry, which introduce severe artifacts at low resolutions and errors at the center of complex objects (e.g., Siemens star) even at higher resolutions [S2]. The method is implemented in the Dr. TVAM framework, which uses physically-based differentiable rendering to optimize patterns for TVAM [S1, unofficial].

## Sources
[S1] Dr. TVAM – Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://github.com/rgl-epfl/drtvam, fetched 2026-10-26 (unofficial)
[S2] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
