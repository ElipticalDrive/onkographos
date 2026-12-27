# Chunk Redundancy for Seamless Normals


## Overview
This method generates chunks with redundant voxels beyond their render bounds to allow seamless normal calculation inside the shader [S1, unofficial]. It enables parallel chunk production without seams by expanding the generation domain relative to the rendering domain [S1, unofficial].

## How it works
**Inputs:**
*   Chunk ID and global seed for deterministic procedural generation [S1, unofficial].
*   Render bounds for the current chunk [S1, unofficial].
*   Redundancy factor (explicitly 1.25 in the source implementation) [S1, unofficial].

**Outputs:**
*   A voxel grid containing procedural data used for rendering and normal calculation [S1, unofficial].
*   Normal vectors calculated per-voxel inside the shader [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array or 3D texture [G].
*   **Dimensions:** The grid dimensions $D_{gen}$ are scaled by a redundancy factor relative to the render dimensions $D_{render}$ [S1, unofficial].
    $$ D_{gen} = \lceil 1.25 \times D_{render} \rceil $$
    The redundancy factor is explicitly set to 1.25 in the source implementation [S1, unofficial].

**Steps:**
1.  **Generate Voxels:** Generate voxels for each chunk at 1.25 times the render dimensions [S1, unofficial].
2.  **Render Pass:** Render only within the chunk's original bounds [S1, unofficial].
3.  **Normal Calculation:** Calculate normals seamlessly inside the shader using the redundant voxels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_chunk(chunk_id, render_w, render_h, render_d, redundancy_factor=1.25):
    # 1. Calculate expanded dimensions
    gen_w = int(render_w * redundancy_factor)
    gen_h = int(render_h * redundancy_factor)
    gen_d = int(render_d * redundancy_factor)
    
    # 2. Initialize voxel grid
    voxel_grid = [[[None for _ in range(gen_w)] for _ in range(gen_h)] for _ in range(gen_d)]
    
    # 3. Evaluate procedural function for all voxels in generation bounds
    for z in range(gen_d):
        for y in range(gen_h):
            for x in range(gen_w):
                # Map local voxel coordinate to world/object space [G]
                world_pos = (x, y, z)
                # Evaluate density deterministically based on chunk ID and seed [G]
                density = 0.0
                voxel_grid[z][y][x] = density
                
    return voxel_grid, gen_w, gen_h, gen_d

def march_ray(voxel_grid, o, d, step_size=0.5, max_steps=100):
    # 4. Render only within render bounds by marching a ray through the grid
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    t = 0.0
    
    for _ in range(max_steps):
        # Calculate current sample position
        pos = [o[i] + t * d[i] for i in range(3)]
        
        # Sample voxel at current position, clamping to grid bounds
        gx, gy, gz = int(pos[0]), int(pos[1]), int(pos[2])
        gx = max(0, min(gx, len(voxel_grid[0][0]) - 1))
        gy = max(0, min(gy, len(voxel_grid[0]) - 1))
        gz = max(0, min(gz, len(voxel_grid) - 1))
        
        density = voxel_grid[gz][gy][gx]
        
        # Front-to-back compositing
        contrib = density * step_size
        color[0] += (1.0 - alpha) * density * step_size
        color[1] += (1.0 - alpha) * density * step_size
        color[2] += (1.0 - alpha) * density * step_size
        alpha += contrib
        
        t += step_size
        if alpha >= 1.0:
            break
            
    return color + [alpha]

def calculate_normal(voxel_grid, x, y, z):
    # 5. Seamless normal calculation using redundant data
    # Sample neighbors. Because grid is oversized, neighbors at boundary
    # are valid data from the redundant generation region [S1, unofficial].
    # Clamp indices to grid bounds to prevent out-of-bounds access
    gx, gy, gz = x, y, z
    w, h, d = len(voxel_grid[0][0]), len(voxel_grid[0]), len(voxel_grid)
    
    dx = voxel_grid[gz][gy][min(gx + 1, w - 1)][0] - voxel_grid[gz][gy][max(gx - 1, 0)][0]
    dy = voxel_grid[gz][min(gy + 1, h - 1)][gx][0] - voxel_grid[gz][max(gy - 1, 0)][gx][0]
    dz = voxel_grid[min(gz + 1, d - 1)][gy][gx][0] - voxel_grid[max(gz - 1, 0)][gy][gx][0]
    
    length = (dx*dx + dy*dy + dz*dz)**0.5
    if length == 0:
        return (0.0, 0.0, 1.0)
    return (dx/length, dy/length, dz/length)
```

**Edge Cases and Pitfalls:** Boundary sampling must clamp indices to the expanded grid dimensions to avoid out-of-bounds errors when calculating normals or marching rays near the chunk edges. If the redundancy factor is too small, normal gradients across chunk boundaries will still exhibit discontinuities.

## Subtopics

### Toroidal Volume Tiling
This variant applies to volumetric fur or microgeometry where the volume wraps around a model surface [S2, unofficial]. Instead of spatial redundancy, it tiles the volume toroidally across the UV map of the model to ensure seamless projection without seams [S2, unofficial]. It requires careful generation to avoid boundary artifacts and relies on UV mapping that minimizes distortion to ensure smooth fur without local distortions [S2, unofficial].

## Operating characteristics
Parallel chunk generation is enabled [S1, unofficial]. Performance trade-offs are not specified in the sources.

## Background
This method was described in the context of the VoxelQuest engine, where it was used to generate seamless normals for procedural chunks in a top-down voxel generation pipeline [S1, unofficial]. The deterministic nature of the generation allows chunks to be regenerated on demand [S1, unofficial].

## Sources
[S1] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
[S2] A Volumetric Approach to Rendering Microgeometry Using PRT, https://www.cs.umbc.edu/~ugrad/honors/theses/JohnKloetzli.pdf, fetched 2026-10-28 (unofficial)
