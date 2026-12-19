# Gradient-Isosurface Texture Packing


## Overview
Gradient-Isosurface Texture Packing is a data layout strategy for 3D volume textures that stores surface gradients in the RGB components and the original scalar isovalue in the Alpha component [S1, unofficial]. This allows a single texture to serve as both the data source for shading and the classification source, eliminating the need for a second texture copy or runtime gradient calculation [S1, unofficial]. It sets itself apart from [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) by storing gradient normals alongside the isovalue in a single texture, and from [Uniform Grid](920-uniform-grid.md) by leveraging hardware interpolation for shading normals [S2].

## How it works
**Inputs:** A 3D volume dataset with scalar values $V(x,y,z)$ and computed gradient vectors $\nabla V(x,y,z) = (G_x, G_y, G_z)$ [S2].
**Outputs:** A 3D volume texture $T$ with four components per voxel, where RGB stores the gradient and Alpha stores the original scalar/isovalue [S1, unofficial].

**Data Structures:**
The texture stores four components per voxel:
- $R = G_x$ (Gradient X component)
- $G = G_y$ (Gradient Y component)
- $B = G_z$ (Gradient Z component)
- $A = V$ (Original scalar/isovalue)
Sources note that implementations used four 8-bit values loaded into an RGB-type texture map, while the tutorial specifies 16-bit floats (HalfVector4) [S2][S1, unofficial].

**Steps:**
1. **Gradient Computation:** Compute the gradient $\nabla V$ for each voxel [S2]. The central difference scheme calculates the gradient using adjacent samples: $\nabla V(x,y,z) \approx (V(x+1,y,z) - V(x-1,y,z), V(x,y+1,z) - V(x,y-1,z), V(x,y,z+1) - V(x,y,z-1))$ [S2]. Sources cite high-quality Sobel filters for offline computation [S2]. Optional filtering includes averaging neighboring gradients or applying a separable 3D Gaussian kernel to smooth them [S1, unofficial].
2. **Pack Data:** Construct a packed array for each voxel containing the gradient components and the original scalar value [S1, unofficial].
3. **Upload:** Upload the packed array to the GPU as a 3D volume texture [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_gradients(volume_data: list, resolution: int):
    """Pack gradients and isovalue into a 3D texture format."""
    packed_volume = [[[None for _ in range(resolution)] for _ in range(resolution)] for _ in range(resolution)]
    for z in range(resolution):
        for y in range(resolution):
            for x in range(resolution):
                gx = volume_data[min(x+1, resolution-1)][y][z] - volume_data[max(x-1, 0)][y][z]
                gy = volume_data[x][min(y+1, resolution-1)][z] - volume_data[x][max(y-1, 0)][z]
                gz = volume_data[x][y][min(z+1, resolution-1)] - volume_data[x][y][max(z-1, 0)]
                norm = (gx**2 + gy**2 + gz**2)**0.5
                if norm > 0.0:
                    gx, gy, gz = gx/norm, gy/norm, gz/norm
                packed_volume[z][y][x] = (gx, gy, gz, volume_data[x][y][z])
    return packed_volume

def sample_packed_texture(packed_volume: list, pos: tuple, resolution: int):
    """Sample the packed texture to retrieve normal and isovalue."""
    x, y, z = pos
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    ix = max(0, min(ix, resolution - 1))
    iy = max(0, min(iy, resolution - 1))
    iz = max(0, min(iz, resolution - 1))
    
    def get_v(dx, dy, dz):
        px = max(0, min(ix + dx, resolution - 1))
        py = max(0, min(iy + dy, resolution - 1))
        pz = max(0, min(iz + dz, resolution - 1))
        return packed_volume[pz][py][px]
        
    def lerp(a, b, t): return a + t * (b - a)
    
    r = lerp(lerp(lerp(get_v(0,0,0)[0], get_v(1,0,0)[0], fx), lerp(get_v(0,1,0)[0], get_v(1,1,0)[0], fx), fy),
             lerp(lerp(get_v(0,0,1)[0], get_v(1,0,1)[0], fx), lerp(get_v(0,1,1)[0], get_v(1,1,1)[0], fx), fy), fz)
    g = lerp(lerp(lerp(get_v(0,0,0)[1], get_v(1,0,0)[1], fx), lerp(get_v(0,1,0)[1], get_v(1,1,0)[1], fx), fy),
             lerp(lerp(get_v(0,0,1)[1], get_v(1,0,1)[1], fx), lerp(get_v(0,1,1)[1], get_v(1,1,1)[1], fx), fy), fz)
    b = lerp(lerp(lerp(get_v(0,0,0)[2], get_v(1,0,0)[2], fx), lerp(get_v(0,1,0)[2], get_v(1,1,0)[2], fx), fy),
             lerp(lerp(get_v(0,0,1)[2], get_v(1,0,1)[2], fx), lerp(get_v(0,1,1)[2], get_v(1,1,1)[2], fx), fy), fz)
    a = lerp(lerp(lerp(get_v(0,0,0)[3], get_v(1,0,0)[3], fx), lerp(get_v(0,1,0)[3], get_v(1,1,0)[3], fx), fy),
             lerp(lerp(get_v(0,0,1)[3], get_v(1,0,1)[3], fx), lerp(get_v(0,1,1)[3], get_v(1,1,1)[3], fx), fy), fz)
    return (r, g, b), a
```

**Parameters:**
- **Gradient Filter:** Sobel or Central Difference. Sobel is preferred for offline quality [S2].
- **Texture Format:** Supports 4 components per voxel. Older hardware implementations used 8-bit values, while the tutorial specifies 16-bit floats [S2][S1, unofficial].

**Edge Cases:**
- **Zero Gradient:** If the gradient magnitude is zero, normalization fails. [G] Set gradient to $(0,0,0)$ or a default normal.
- **Boundary Conditions:** Central differences require neighbors outside the volume. [G] Clamp coordinates to the nearest boundary voxel.

## Subtopics

### Pre-computed Gradient Resampling
A technique where volume gradients are pre-computed and stored in texture memory alongside density data, allowing the texture mapping hardware to interpolate both density and gradients during resampling [S2]. It sets itself apart from Sommer et al.'s method, which computes gradients from a second copy of the volume in main memory (slower for translucent projections), by using hardware interpolation for throughput [S2]. Choose this when dynamic lighting and high-quality shading are required without reloading textures [S2].

## Operating characteristics
- **Time Complexity:** Gradient computation is performed serially offline [S2]. Rendering shading is $O(1)$ per sample without extra texture fetches for normals [S1, unofficial].
- **Memory Complexity:** Requires 4 components per voxel [S1, unofficial].
- **Performance:** Computing gradients for a $256^3$ volume takes 12 seconds on a 200MHz CPU [S2]. Rendering speed depends on the base ray-casting implementation but benefits from reduced memory bandwidth for shading data [S2].
- **Strengths:** Hardware-accelerated interpolation of normals [S2].
- **Limitations:** Gradients are static and require recomputation for dynamic volumes [S2]. Offline computation cost [S2].

## Background
Originated from early 3D texture mapping hardware acceleration research [S2]. Cullip and Neumann described a method utilizing the PixelFlow machine that pre-computed gradient components [S2]. Sommer et al. proposed resampling texture volumes in planes parallel to image pixels [S2]. The specific packing of gradients into RGB and isovalue into Alpha is detailed in unofficial tutorials [S1, unofficial].

## Sources
[S1] Volume Rendering 102: Transfer Functions, http://graphicsrunner.blogspot.com/2009/01/volume-rendering-102-transfer-functions.html, fetched 2026-10-28 (unofficial)
[S2] High-Quality Volume Rendering Using Texture Mapping ..., https://cfcs.pku.edu.cn/baoquan/docs/20180622110034067331.pdf, fetched 2026-10-27
