# Worley Edge Erosion (F2 - F1)

Also called: Cellular boundary noise, Worley Noise (F2-F1 Cellular-Edge), cellular-edge distance

## Overview
Worley Edge Erosion generates crystalline edge erosion textures by computing the difference between the second nearest neighbor distance ($F2$) and the nearest neighbor distance ($F1$) in Worley noise [S1, unofficial]. Unlike standard Worley noise which uses inverted $F1$ to produce smooth billowy blobs, this method produces structured cloud masses with natural, fibrous boundaries suitable for volumetric cloud rendering [S2, unofficial]. It serves as the base shape component in erosion models where high-frequency detail subtracts from this structured shape [S2, unofficial].

## How it works
**Inputs:**
- Query point $P = (x, y, z)$ in 3D space [S1, unofficial].
- Grid resolution parameter `size` (integer) [S2, unofficial].

**Outputs:**
- Scalar value $V \in [0.0, 1.0]$ representing the cellular-edge distance [S1, unofficial].

**Data Structures:**
- Feature points are stored in a 3D grid [S2, unofficial].
- The grid dimensions are determined by `cell_count = size / 8` [S2, unofficial].
- Each cell contains one feature point generated using a 3D-correlated jitter hash [S2, unofficial].

**Algorithm Steps:**
1. Calculate `cell_count` as `size / 8` [S2, unofficial].
2. Initialize $f1 = 1.0$ and $f2 = 1.0$ [S1, unofficial].
3. Determine the base grid cell indices for $P$ using `cell_size = 1.0 / cell_count` [G].
4. Iterate over neighbor offsets $(di, dj, dk) \in \{-1, 0, 1\}^3$ [S1, unofficial].
5. For each offset, compute the cell coordinates and generate a feature point $Q$ using a 3D-correlated jitter hash based on the cell coordinates and a seed [S2, unofficial].
6. Compute the Euclidean distance $dist = \|P - Q\|$ [S1, unofficial].
7. Update nearest neighbors: if $dist < f1$, set $f2 = f1$ and $f1 = dist$; else if $dist < f2$, set $f2 = dist$ [S1, unofficial].
8. Compute $V = f2 - f1$ and clamp to $[0.0, 1.0]$ using $\max(0.0, \min(1.0, V))$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def worley_edge_erosion(x, y, z, size, seed=0):
    """
    Computes the F2 - F1 cellular-edge distance for Worley noise.
    
    Args:
        x, y, z: Coordinates of the query point.
        size: Resolution dimension (integer).
        seed: Random seed for feature point generation.
        
    Returns:
        Clamped scalar value in [0.0, 1.0].
    """
    # 1. Grid setup
    cell_count = size // 8
    cell_size = 1.0 / cell_count
    
    # 2. Initialization
    f1 = 1.0
    f2 = 1.0
    
    # 3. Base cell indices for the query point
    base_i = int(x * cell_count)
    base_j = int(y * cell_count)
    base_k = int(z * cell_count)
    
    # 4. Iterate over neighbor grid cells {-1, 0, 1}^3
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                # 5. Generate feature point Q using 3D-correlated jitter hash
                cell_i = base_i + di
                cell_j = base_j + dj
                cell_k = base_k + dk
                
                # [G] Deterministic 3D-correlated hash mapping cell coordinates to [0, 1]^3
                h = cell_i * 374761393 + cell_j * 668265263 + cell_k * 1274126177 + seed
                h = (h ^ (h >> 13)) & 0xFFFFFFFF
                h = (h * 1103515245 + 12345) & 0xFFFFFFFF
                jitter_x = ((h & 0xFFFF) / 65536.0) - 0.5
                
                h = (h ^ (h >> 13)) & 0xFFFFFFFF
                h = (h * 1103515245 + 12345) & 0xFFFFFFFF
                jitter_y = ((h & 0xFFFF) / 65536.0) - 0.5
                
                h = (h ^ (h >> 13)) & 0xFFFFFFFF
                h = (h * 1103515245 + 12345) & 0xFFFFFFFF
                jitter_z = ((h & 0xFFFF) / 65536.0) - 0.5
                
                # Feature point Q in normalized space
                qx = (cell_i + jitter_x) * cell_size
                qy = (cell_j + jitter_y) * cell_size
                qz = (cell_k + jitter_z) * cell_size
                
                # 6. Distance calculation
                dx = x - qx
                dy = y - qy
                dz = z - qz
                dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                
                # 7. Update nearest neighbors
                if dist < f1:
                    f2 = f1
                    f1 = dist
                elif dist < f2:
                    f2 = dist
                    
    # 8. Result calculation and clamping
    result = f2 - f1
    if result < 0.0:
        result = 0.0
    elif result > 1.0:
        result = 1.0
        
    return result
```

**Parameters:**
- `size`: Integer resolution dimension. Typical values are 128 or 256 [S2, unofficial].
- `cell_count`: Derived as `size / 8` [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Axis-aligned artifacts:** If the jitter hash is not 3D-correlated, visible artifacts may appear along the grid axes [S2, unofficial].
- **Precision:** The result is clamped to $[0.0, 1.0]$ to handle potential negative values from $F2 - F1$ due to floating-point inaccuracies or boundary conditions [S1, unofficial].

## Operating characteristics
- The method checks a fixed $3 \times 3 \times 3 = 27$ neighborhood of cells per query point [S1, unofficial].
- Memory usage scales with the grid resolution `size` [S2, unofficial].
- The technique is used in the Aether Engine for volumetric cloud rendering [S2, unofficial].
- Strengths include producing structured, fibrous boundaries that mimic natural cloud edges, which is superior to the smooth blobs of inverted F1 [S2, unofficial].
- Limitations include a crystalline nature that may not suit all volumetric effects, and the requirement for careful tuning of the erosion model when combined with other noise functions [S2, unofficial].
- It should be used when rendering volumetric clouds with distinct, eroded edges [S2, unofficial].
- It should not be used when smooth, billowy cloud shapes are desired without edge definition [S2, unofficial].

## Background
The method was developed as part of the Aether Engine's volumetric cloud upgrade, aiming to achieve Horizon Zero Dawn / KONG (Decima/Nubis) quality [S2, unofficial]. It was implemented in July 2026 by ruochenhua to replace the previous inverted F1 distance approach [S2, unofficial]. The technique is used in the `worley_noise_3d` function within the Aether Engine [S2, unofficial].

## Sources
[S1] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S2] [Cloud] Rewrite Worley and Perlin-Worley noise for true shape erosion, https://github.com/ruochenhua/AetherEngine/issues/109, fetched 2026-11-08 (unofficial)
