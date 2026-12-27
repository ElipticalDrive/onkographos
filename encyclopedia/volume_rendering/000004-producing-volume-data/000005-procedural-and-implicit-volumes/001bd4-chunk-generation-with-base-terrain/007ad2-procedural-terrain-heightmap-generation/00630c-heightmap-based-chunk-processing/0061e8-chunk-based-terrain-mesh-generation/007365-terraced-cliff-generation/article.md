# Terraced Cliff Generation

Also called: Map-Edge Border Construction

## Overview
Terraced Cliff Generation constructs a 3D terrain mesh and corresponding physics colliders for linear "runs" (segments between two start and end points) by creating stepped strata that rise outward from the map center [S1, unofficial]. It differs from general procedural terrain by generating geometry specifically for boundary edges using a fixed number of terraces and coarse voxel discretization, backed by merged fixed cuboid colliders for efficient physics simulation [S1, unofficial].

## How it works
**Inputs:**
- Start point $(f_x, f_z)$ and end point $(t_x, t_z)$ in world coordinates [S1, unofficial].
- `height`: Total vertical rise of the cliff [S1, unofficial].
- `depth`: Total inward width of the cliff structure [S1, unofficial].
- `T`: Number of terraces, fixed at 6 in the code (comment suggests $\le 8$) [S1, unofficial].
- `cv`: Voxel size constant, fixed at 0.5 [S1, unofficial].
- `W.skinThickness`: Thickness of the buried foundation layer [S1, unofficial].
- `B.wallHeight`: Height of the clearance wall [S1, unofficial].

**Outputs:**
- A voxel mesh representing the cliff geometry [S1, unofficial].
- A set of fixed rigid body colliders for physics [S1, unofficial].

**Data Structures:**
- Voxel Grid: 3D array of dimensions $[n_{lx}, n_{ly}, n_{lz}]$ [S1, unofficial].
- Collider List: Array of cuboid definitions with position, half-extents, and material properties [S1, unofficial].

**Parameters:**
- `T = 6`
- `cv = 0.5`
- `skinThickness`: Not given in the sources.
- `wallHeight`: Not given in the sources.

**Steps:**

1.  **Compute Run Vector and Orientation:**
    Calculate the run vector components:
    $$ dx = t_x - f_x $$
    $$ dz = t_z - f_z $$
    Calculate the length $L$:
    $$ L = \sqrt{dx^2 + dz^2} $$
    Compute the unit tangent vector $(u_x, u_z)$:
    $$ u_x = \frac{dx}{L}, \quad u_z = \frac{dz}{L} $$
    Compute the initial outward normal candidate $(n_x, n_z)$:
    $$ n_x = -u_z, \quad n_z = u_x $$
    Calculate the midpoint $(m_x, m_z)$:
    $$ m_x = \frac{f_x + t_x}{2}, \quad m_z = \frac{f_z + t_z}{2} $$
    Check if the normal points towards the map center (assumed origin) by evaluating $n_x m_x + n_z m_z < 0$ [S1, unofficial]. If true, flip the direction to ensure terraces face away from the map center:
    $$ u_x = -u_x, \quad u_z = -u_z $$
    $$ n_x = u_z, \quad n_z = -u_x $$
    Set the origin for the cliff to the end point $(t_x, t_z)$ if flipped, otherwise $(f_x, f_z)$ [S1, unofficial].

2.  **Calculate Voxel Grid Dimensions:**
    $$ n_{lx} = \max(1, \text{round}(L / cv)) $$
    $$ n_{ly} = \max(1, \text{round}(height / cv)) $$
    $$ n_{lz} = \max(1, \text{round}(depth / cv)) $$
    The voxel grid has dimensions $[n_{lx}, n_{ly}, n_{lz}]$ with voxel size $cv$ and origin at bedrock level $(0,0,0)$ in local space [S1, unofficial].

3.  **Define Terrace Height Function:**
    The height of the terrace top at a given inward distance $d$ from the outer face is:
    $$ k = \min(T - 1, \max(0, \lfloor (d / depth) \cdot T \rfloor)) $$
    $$ \text{topAt}(d) = W.skinThickness + \frac{height \cdot (T - k)}{T} $$
    For the voxel grid, the inward distance for a voxel at index $lz$ is $zpos = (lz + 0.5) \cdot cv$ [S1, unofficial].

4.  **Define Voxel Presence Function:**
    For a voxel at local coordinates $(u, y, z)$ (where $u$ is along the run, $y$ is height, $z$ is depth/inward):
    - Convert local $y$ to world Y: $w_y = y \cdot cv$ [S1, unofficial].
    - If $w_y < W.skinThickness$, the voxel is solid (1) (buried foundation) [S1, unofficial].
    - Else, the voxel is solid (1) if $w_y < \text{topAt}((z + 0.5) \cdot cv)$, else empty (0) [S1, unofficial].

5.  **Handle Coordinate Mapping:**
    The inward distance $t$ is measured from the outer face. For high-coordinate edges ($sign > 0$), the local index $t$ runs backwards: $t = n_{lz} - 1 - t_i$. For low-coordinate edges, $t = t_i$ [S1, unofficial].

6.  **Generate Voxel Mesh:**
    - Iterate over $u \in [0, n_{lx})$, $y \in [0, n_{ly})$, $z \in [0, n_{lz})$ [S1, unofficial].
    - Determine if the voxel is solid using the presence function [S1, unofficial].
    - If solid, assign a color using a jittered color lookup based on a seed derived from edge orientation to ensure consistent but varied coloring across edges [S1, unofficial].
    - Construct the mesh geometry from the solid voxels [S1, unofficial].

7.  **Create Transformation Matrix:**
    - Basis vectors:
      - X-axis (along run): $(u_x, 0, u_z)$
      - Y-axis (up): $(0, 1, 0)$
      - Z-axis (outward normal): $(n_x, 0, n_z)$
    - Convert this basis to a quaternion $q$ [S1, unofficial].
    - Apply rotation $q$ and translation $(origin_x, 0, origin_z)$ to the voxel mesh [S1, unofficial].

8.  **Create Physics Colliders:**
    - Create a fixed rigid body at $(origin_x, 0, origin_z)$ with rotation $q$ [S1, unofficial].
    - **Clearance Wall:** Create one tall collider at the outer face [S1, unofficial].
      - Extends from bedrock ($y=0$) to $W.skinThickness + B.wallHeight$ [S1, unofficial].
      - This is the only invisible part [S1, unofficial].
    - **Terrace Colliders:** For each terrace $k$ from $0$ to $T-1$:
      - Calculate height $h_{top}$:
        $$ h_{top} = \frac{height \cdot (k + 1)}{T} $$
      - Calculate depth bounds $z_{t0}, z_{t1}$:
        $$ z_{t0} = \frac{k}{T} \cdot depth $$
        $$ z_{t1} = \frac{k + 1}{T} \cdot depth $$
      - Calculate half-extents:
        - $halfX = \frac{n_{lx} \cdot cv}{2}$
        - $halfY = h_{top} / 2$
        - $halfZ = (z_{t1} - z_{t0}) / 2$
      - Calculate center position in local space (before rotation):
        - $c_x = halfX$
        - $c_y = h_{top} / 2$
        - $c_z = (z_{t0} + z_{t1}) / 2$
      - Create a cuboid collider with these half-extents, translated to $(c_x, c_y, c_z)$, with friction 0.9 and restitution 0.0 [S1, unofficial].
      - Attach this collider to the fixed rigid body [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_terraced_cliff(fx, fz, tx, tz, height, depth, T=6, cv=0.5, skin_thickness=0.0, wall_height=0.0):
    # 1. Compute Run Vector and Orientation
    dx = tx - fx
    dz = tz - fz
    L = math.hypot(dx, dz)
    if L == 0:
        return [], [] # Degenerate case [G]

    ux = dx / L
    uz = dz / L
    
    # Initial outward normal candidate
    nx = -uz
    nz = ux
    
    # Midpoint
    mx = (fx + tx) / 2
    mz = (fz + tz) / 2
    
    # Check orientation relative to map center (assumed origin)
    if nx * mx + nz * mz < 0:
        ux = -ux
        uz = -uz
        nx = uz
        nz = -ux
        origin_x = tx
        origin_z = tz
    else:
        origin_x = fx
        origin_z = fz
        
    # 2. Calculate Voxel Grid Dimensions
    n_lx = max(1, round(L / cv))
    n_ly = max(1, round(height / cv))
    n_lz = max(1, round(depth / cv))
    
    # 3. Define Terrace Height Function
    def top_at(dist):
        k = min(T - 1, max(0, int((dist / depth) * T)))
        return skin_thickness + (height * (T - k)) / T
    
    # 4. Generate Voxel Data
    voxels = []
    for u in range(n_lx):
        for y in range(n_ly):
            for z in range(n_lz):
                wy = y * cv
                if wy < skin_thickness:
                    solid = 1
                else:
                    solid = 1 if wy < top_at((z + 0.5) * cv) else 0
                
                if solid:
                    # Deterministic jittered color based on coordinates and edge orientation [G]
                    color = jittered_color(u, y, z, origin_x, origin_z)
                    voxels.append((u, y, z, color))
                    
    # 5. Create Transformation Matrix (Quaternion)
    basis_x = (ux, 0, uz)
    basis_y = (0, 1, 0)
    basis_z = (nx, 0, nz)
    quaternion = quaternion_from_basis(basis_x, basis_y, basis_z)
    
    # 6. Create Physics Colliders
    colliders = []
    
    # Clearance Wall at outer face (local Z=0)
    wall_h = skin_thickness + wall_height
    colliders.append({
        'type': 'cuboid',
        'position': (origin_x, wall_h / 2, origin_z),
        'half_extents': (n_lx * cv / 2, wall_h / 2, depth / 2),
        'friction': 0.9,
        'restitution': 0.0
    })
    
    # Terrace Colliders
    for k in range(T):
        h_top = (height * (k + 1)) / T
        zt0 = (k / T) * depth
        zt1 = ((k + 1) / T) * depth
        
        half_x = (n_lx * cv) / 2
        half_y = h_top / 2
        half_z = (zt1 - zt0) / 2
        
        center_x = half_x
        center_y = h_top / 2
        center_z = (zt0 + zt1) / 2
        
        # Transform center to world space
        world_center = transform_point((center_x, center_y, center_z), quaternion, (origin_x, 0, origin_z))
        
        colliders.append({
            'type': 'cuboid',
            'position': world_center,
            'half_extents': (half_x, half_y, half_z),
            'friction': 0.9,
            'restitution': 0.0
        })
        
    return voxels, colliders

def quaternion_from_basis(bx, by, bz):
    # Standard basis-to-quaternion conversion [G]
    m00, m01, m02 = bx
    m10, m11, m12 = by
    m20, m21, m22 = bz
    trace = m00 + m11 + m22
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        return (0.25 / s, (m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s)
    elif (m00 > m11) and (m00 > m22):
        s = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        return ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        return ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
        return ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)

def transform_point(p, q, t):
    # Apply quaternion rotation q and translation t to point p [G]
    qx, qy, qz, qw = q
    x, y, z = p
    ix = x * qw + y * qz - z * qy
    iy = y * qw + z * qx - x * qz
    iz = z * qw + x * qy - y * qx
    iw = -x * qx - y * qy - z * qz
    rx = ix * qw + iw * -qx + iy * -qz - iz * -qy
    ry = iy * qw + iw * -qy + iz * -qx - ix * -qz
    rz = iz * qw + iw * -qz + ix * -qy - iy * -qx
    return (rx + t[0], ry + t[1], rz + t[2])

def jittered_color(u, y, z, ox, oz):
    # Simple deterministic hash for consistent varied coloring [G]
    seed = int(ox) ^ int(oz)
    h = (u * 374761393 + y * 668265263 + z * 1274126177 + seed) & 0xFFFFFF
    return ((h >> 16) & 0xFF, (h >> 8) & 0xFF, h & 0xFF)
```

**Edge Cases and Pitfalls:**
- **Zero Length Run:** If $L=0$, the cliff cannot be generated. The code should handle this degenerate case [G].
- **Precision:** Floating point comparisons for voxel presence should be consistent [G].
- **Orientation:** The orientation flip logic is critical for ensuring terraces face away from the map center. Incorrect orientation leads to incorrect geometry [S1, unofficial].
- **Collider Alignment:** The clearance wall position and dimensions must match the outer face exactly. Exact alignment with the voxel mesh and terrace colliders is required for seamless physics [G].

## Operating characteristics
- **Performance:** The use of coarse voxels ($cv=0.5$) and fixed number of terraces ($T=6$) keeps the geometry simple and efficient for real-time rendering and physics [S1, unofficial].
- **Strengths:** Simple, deterministic, efficient for boundary generation [S1, unofficial].
- **Limitations:** Fixed structure, not adaptable to arbitrary terrain shapes. Only suitable for linear runs [S1, unofficial].

## Background
This method is part of the "voxel-demolition" project, a game engine implementation [S1, unofficial]. It is used to generate boundary cliffs for the game map, providing both visual structure and physics collision for the game world [S1, unofficial].

## Sources
[S1] JerzySukiennik/voxel-demolition, https://github.com/JerzySukiennik/voxel-demolition, fetched 2026-10-28 (unofficial)
