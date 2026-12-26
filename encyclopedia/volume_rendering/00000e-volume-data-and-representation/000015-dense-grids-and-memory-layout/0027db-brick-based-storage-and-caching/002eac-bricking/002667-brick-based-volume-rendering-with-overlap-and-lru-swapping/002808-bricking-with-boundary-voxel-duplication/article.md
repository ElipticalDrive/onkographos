# Bricking with Boundary Voxel Duplication

Also called: Boundary layer correction, Clipping with pre-integrated volume rendering, Ghost Voxels, Texture Bricking, Volume Boundary Replication

## Overview
Bricking with Boundary Voxel Duplication solves incorrect hardware texture interpolation at the boundaries of subdivided volume bricks [S1]. When a volume is split into independent 3D texture tiles, standard trilinear filtering cannot access neighboring voxels across tile edges, producing visual artifacts [S2, unofficial]. This method duplicates a plane of voxels at each brick boundary so texture units have sufficient data for consistent interpolation [S1][S2, unofficial]. Without it, a view vector parallel to a cut plane produces black strips in the composited image [S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A dense 3D scalar field $V$ of dimensions $D_x \times D_y \times D_z$ [S3, unofficial].
- Output: A set of bricks $B_i$, each containing a local volume of voxels including boundary duplicates [S1].

**Data Structures:**
Each brick is stored as a 3D texture or memory block [G]. For a brick covering global indices $[x_0, x_1] \times [y_0, y_1] \times [z_0, z_1]$, the stored data includes the interior voxels and a replicated boundary plane at each face [S2, S3, unofficial]. The sources describe duplicating "one layer" or "a plane" of voxels at each brick boundary [S2, S3, unofficial]. Exact physical storage dimensions depend on the partitioning scheme and are not given in the sources.

**Steps:**
1. Partition the global volume grid into subvolumes [S3, unofficial].
2. Duplicate one layer of the boundary grid at each subvolume [S3, unofficial]. For example, if Subvolume 1 includes layer 1 to layer $k$, Subvolume 2 includes layer $k$ to layer $n$, with layer $k$ replicated in Subvolume 2 [S3, unofficial].
3. Store ghost voxels persistently with each brick on disk or in memory [S1].
4. Alternatively, compute ghost voxels on-the-fly in a streaming fashion [S1].
5. Perform ray-casting using hardware texture filtering [S2, unofficial]. Because neighboring bricks share a common plane of voxels at their boundary, texture units deliver correct interpolation results across shared planes [S2, unofficial].

**Formulas:**
Let $V_{global}(x,y,z)$ be the global volume. For a brick $B$ covering range $[x_{min}, x_{max}] \times [y_{min}, y_{max}] \times [z_{min}, z_{max}]$: The stored value at the positive boundary is defined as $V_B(x_{max}, y, z) = V_{global}(x_{max}, y, z)$. The shared boundary value between adjacent bricks is $V_{shared}(x_{max}, y, z) = V_{global}(x_{max}, y, z)$. This ensures that when a texture coordinate falls in the boundary region, the interpolation kernel accesses $V_{global}(x_{max}-1, \dots)$ and $V_{global}(x_{max}, \dots)$ correctly, rather than undefined or zero values [S2, unofficial].

**Parameters:**
- Ghost layer thickness: 1 voxel plane [S2, S3, unofficial].
- Brick size: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
- View vector parallel to cut plane causes black strips without replication [S3, unofficial].
- Storing ghost voxels increases disk storage [S1].
- Computing ghost voxels on-the-fly is costly if neighbor bricks are not in cache [S1].
- Modern OpenGL extensions (e.g., `GL_ARB_sparse_texture`) include hardware support for texture filtering across brick boundaries, alleviating the need for ghost voxels to some extent [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_bricks(global_volume, brick_size):
    """
    global_volume: 3D list of shape (Dx, Dy, Dz)
    brick_size: tuple (sx, sy, sz) representing logical brick dimensions
    Returns: List of bricks, where each brick is a 3D list with a 1-voxel overlap on positive sides.
    """
    bricks = []
    dx, dy, dz = len(global_volume), len(global_volume[0]), len(global_volume[0][0])
    sx, sy, sz = brick_size
    
    for z in range(0, dz, sz):
        for y in range(0, dy, sy):
            for x in range(0, dx, sx):
                x_end = min(x + sx, dx)
                y_end = min(y + sy, dy)
                z_end = min(z + sz, dz)
                
                logical = [[[global_volume[i][j][k] for k in range(z, z_end)] 
                            for j in range(y, y_end)] 
                            for i in range(x, x_end)]
                
                h, w, d = len(logical), len(logical[0]), len(logical[0][0])
                
                # Allocate brick with 1-voxel overlap on positive sides [S3, unofficial]
                brick = [[[0 for _ in range(d + 1)] for _ in range(w + 1)] for _ in range(h + 1)]
                
                # Copy logical data to interior (offset by 1)
                for i in range(h):
                    for j in range(w):
                        for k in range(d):
                            brick[i+1][j+1][k+1] = logical[i][j][k]
                
                # Duplicate boundary voxels to ghost layers [S2, S3, unofficial]
                for j in range(w):
                    for k in range(d):
                        brick[h+1][j+1][k+1] = brick[h][j+1][k+1]
                for i in range(h):
                    for k in range(d):
                        brick[i+1][w+1][k+1] = brick[i+1][w][k+1]
                for i in range(h):
                    for j in range(w):
                        brick[i+1][j+1][d+1] = brick[i+1][j+1][d]
                        
                bricks.append(brick)
    return bricks

def render_brick(brick_data, ray_origin, ray_direction):
    """
    Render a single brick using hardware texture filtering.
    brick_data: 3D list with ghost layers.
    """
    # Load brick_data into GPU texture
    # Texture coordinates map to the logical volume (excluding ghost layers)
    # Hardware trilinear interpolation automatically uses ghost layers
    # for boundary samples, ensuring correct values [S2, unofficial].
    pass
```

## Subtopics

### [Continuous Level Transitions](5275-continuous-level-transitions.md)
Maintains continuity of the 3D scalar field at boundaries where adjacent bricks are rendered at different levels of detail (LOD). It adapts finer-level bricks to interpolate correctly from coarser levels, restricting transitions to a difference of at most one level. Choose this when LOD variation is required across brick boundaries.

## Operating characteristics
- Image quality is superior to 2D-texture solutions [S2, unofficial].
- Large volume datasets cause extremely inefficient performance and significantly lower frame rates compared to 2D-textures [S2, unofficial].
- Strengths include eliminating black strips and interpolation artifacts at brick boundaries [S2, S3, unofficial], and enabling straightforward hardware texture filtering [S1].
- Limitations are increased disk storage and memory usage [S1], plus lower frame rates for large datasets [S2, unofficial].
- Use when high image quality is required and hardware does not support cross-brick filtering natively [S1][S2, unofficial].
- Do not use when memory bandwidth or storage is severely constrained, or when hardware supports sparse texture filtering across boundaries [S1].

## Background
The technique originated as a solution to incorrect interpolation artifacts at texture tile boundaries [S2, unofficial]. It is commonly referred to as "ghost voxels" [ILC10] and serves as the standard approach in most bricked ray-casters [BHWB07, FK10] [S1]. The problem of black strips at cut boundaries was identified in early parallel ray-casting algorithms [S3, unofficial]. The use of 3D textures with bricking was shown to be superior to 2D-texture based solutions in image quality [S2, unofficial]. Recent OpenGL extensions like `GL_ARB_sparse_texture` have begun to provide hardware support for this, reducing the reliance on software ghost voxels [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S3] DTIC ADA270501: A Data Distributed Parallel Algorithm for Ray-Traced Volume Rendering, https://archive.org/details/DTIC_ADA270501, fetched 2026-10-26 (unofficial)
