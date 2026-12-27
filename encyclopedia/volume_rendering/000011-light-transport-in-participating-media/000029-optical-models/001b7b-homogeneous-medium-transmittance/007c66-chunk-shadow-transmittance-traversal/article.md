# Chunk Shadow Transmittance Traversal

## Overview
Chunk Shadow Transmittance Traversal computes light transmittance through a single spatial chunk to determine shadowing effects for foliage and terrain materials [S1, unofficial]. It differs from standard homogeneous transmittance by incorporating discrete material queries (leaf, grass, air) and optional displaced leaf intersection tests, allowing for more accurate shadowing in voxel-based environments with complex geometry [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $O$ and direction $D$ (normalized) [G].
- Chunk bounding box in world space [S1, unofficial].
- Voxel size $v$ [S1, unofficial].
- Material grid data (leaf, grass, air classifications) [S1, unofficial].
- Parameters: `VSM_STEPS`, `MIN_TRANS`, `VOLUME_DISPLACED_LEAVES`, `LEAF_LOD_DISP_END`, `LEAF_LIGHT_TRANSMIT`, `GRASS_LIGHT_TRANSMIT` [S1, unofficial].

**Outputs:**
- Total transmittance $T \in [0, 1]$ [S1, unofficial].

**Data Structures:**
- Voxel query result $q$:
  - `q.mat`: Material type (enum: AIR, LEAF, GRASS) [S1, unofficial].
  - `q.bmin`: Bounding box minimum of the voxel [S1, unofficial].
  - `q.size`: Voxel dimensions (typically uniform $v$) [S1, unofficial].

**Steps:**
1. **Initialization:**
   - Calculate voxel size $v$ [S1, unofficial].
   - Calculate nudge distance $n = 0.20 \times v$ [S1, unofficial].
   - Determine chunk bounding box $B_{chunk}$ in world space [S1, unofficial].
   - Compute inverse ray direction $D^{-1} = 1.0 / D$ [S1, unofficial].
   - Calculate entry and exit times $t_{enter}$ and $t_{exit}$ for the ray against $B_{chunk}$ using slab intersection method [S1, unofficial].
   - Set current distance $t_{cur} = \max(t_{enter}, 0.0) + n$ [S1, unofficial].
   - Set transmittance $T = 1.0$ [S1, unofficial].

2. **Traversal Loop:**
   - Iterate $i$ from $0$ to `VSM_STEPS` - 1:
     - If $t_{cur} > t_{exit}$ or $T < \text{MIN\_TRANS}$, break loop [S1, unofficial].
     - Calculate current position $P = O + t_{cur} \cdot D$ [S1, unofficial].
     - Calculate query position $P_q = P + \epsilon \cdot D$ (small epsilon offset to avoid boundary issues) [S1, unofficial].
     - Query material grid at $P_q$ to get $q$ [S1, unofficial].
     - Calculate slab exit time $t_{leave}$ for the current voxel using inverse ray direction and voxel bounds [S1, unofficial].
     - **Material Handling:**
       - **If $q.mat$ is LEAF:**
         - If `VOLUME_DISPLACED_LEAVES` is true:
           - Calculate distance $d$ from camera to $P$.
           - If $d < \text{LEAF\_LOD\_DISP\_END}$:
             - Perform displaced intersection test `leaf_displaced_cube_hit` between ray and leaf geometry [S1, unofficial].
             - If hit, $T = T \times \text{LEAF\_LIGHT\_TRANSMIT}$ [S1, unofficial].
           - Else:
             - $T = T \times \text{LEAF\_LIGHT\_TRANSMIT}$ [S1, unofficial].
         - Else:
           - $T = T \times \text{LEAF\_LIGHT\_TRANSMIT}$ [S1, unofficial].
         - Update $t_{cur} = \max(t_{leave}, t_{cur}) + n$ [S1, unofficial].
       - **If $q.mat$ is GRASS:**
         - $T = T \times \text{GRASS\_LIGHT\_TRANSMIT}$ [S1, unofficial].
         - Update $t_{cur} = \max(t_{leave}, t_{cur}) + n$ [S1, unofficial].
       - **If $q.mat$ is AIR:**
         - Update $t_{cur} = \max(t_{leave}, t_{cur}) + n$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def chunk_shadow_transmittance(ray_origin, ray_dir, chunk_bbox, voxel_size, material_grid, config):
    """
    Compute transmittance through a chunk for shadowing.
    
    Args:
        ray_origin: tuple of 3 floats, ray origin.
        ray_dir: tuple of 3 floats, normalized ray direction.
        chunk_bbox: tuple of (min_xyz, max_xyz), chunk bounds in world space.
        voxel_size: float, size of a single voxel.
        material_grid: function, queries material at world position.
        config: object containing parameters.
        
    Returns:
        float, total transmittance.
    """
    # Constants
    NUDGE = 0.20 * voxel_size
    MAX_STEPS = config.VSM_STEPS
    MIN_TRANS = config.MIN_TRANS
    DISPLACED_LEAVES = config.VOLUME_DISPLACED_LEAVES
    LEAF_LOD_END = config.LEAF_LOD_DISP_END
    LEAF_TRANSMIT = config.LEAF_LIGHT_TRANSMIT
    GRASS_TRANSMIT = config.GRASS_LIGHT_TRANSMIT
    
    # Inverse ray direction
    inv_ray_dir = tuple(1.0 / d if d != 0.0 else 1e9 for d in ray_dir)
    
    # Slab intersection for chunk
    t_min = [(chunk_bbox[0][i] - ray_origin[i]) * inv_ray_dir[i] for i in range(3)]
    t_max = [(chunk_bbox[1][i] - ray_origin[i]) * inv_ray_dir[i] for i in range(3)]
    t_enter = max(min(t_min[i], t_max[i]) for i in range(3))
    t_exit = min(max(t_min[i], t_max[i]) for i in range(3))
    
    # Initialize
    t_cur = max(t_enter, 0.0) + NUDGE
    transmittance = 1.0
    
    for _ in range(MAX_STEPS):
        if t_cur > t_exit or transmittance < MIN_TRANS:
            break
            
        # Current position
        pos = tuple(ray_origin[i] + ray_dir[i] * t_cur for i in range(3))
        
        # Query position with epsilon offset
        epsilon = 1e-4
        pq = tuple(pos[i] + ray_dir[i] * epsilon for i in range(3))
        
        # Query material
        q = material_grid.query(pq)
        
        # Slab exit for current voxel
        t_min_v = [(q.bmin[i] - pos[i]) * inv_ray_dir[i] for i in range(3)]
        t_max_v = [(q.bmin[i] + q.size[i] - pos[i]) * inv_ray_dir[i] for i in range(3)]
        t_leave = max(min(t_min_v[i], t_max_v[i]) for i in range(3))
        
        if q.mat == "LEAF":
            if DISPLACED_LEAVES:
                dist_to_cam = sum((pos[i] - ray_origin[i])**2 for i in range(3))**0.5
                if dist_to_cam < LEAF_LOD_END:
                    # Displaced intersection test
                    # Implementation details for displaced leaf geometry intersection not given in source
                    hit = False
                    if hit:
                        transmittance *= LEAF_TRANSMIT
                else:
                    transmittance *= LEAF_TRANSMIT
            else:
                transmittance *= LEAF_TRANSMIT
            t_cur = max(t_leave, t_cur) + NUDGE
            
        elif q.mat == "GRASS":
            transmittance *= GRASS_TRANSMIT
            t_cur = max(t_leave, t_cur) + NUDGE
            
        elif q.mat == "AIR":
            t_cur = max(t_leave, t_cur) + NUDGE
            
    return transmittance
```

**Parameters:**
- `VSM_STEPS`: Maximum number of steps in the traversal loop [S1, unofficial].
- `MIN_TRANS`: Minimum transmittance threshold to break early from the loop [S1, unofficial].
- `VOLUME_DISPLACED_LEAVES`: Boolean flag enabling displaced leaf shadow testing [S1, unofficial].
- `LEAF_LOD_DISP_END`: Distance threshold beyond which displaced leaf intersection is skipped in favor of simple transmission [S1, unofficial].
- `LEAF_LIGHT_TRANSMIT`: Transmission factor applied when a leaf is hit or when skipping displaced intersection [S1, unofficial].
- `GRASS_LIGHT_TRANSMIT`: Transmission factor applied when grass is hit [S1, unofficial].
- `nudge_s`: Step nudge distance, calculated as $0.20 \times \text{voxel\_size}$ to prevent self-intersection [S1, unofficial].

**Edge Cases and Pitfalls:**
- Self-intersection: prevented by nudge distance [S1, unofficial].
- Precision issues at voxel boundaries: mitigated by epsilon offset in query position [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] aleksanderhan/voxel-engine-v0, https://github.com/aleksanderhan/voxel-engine-v0, fetched 2026-11-06 (unofficial)
