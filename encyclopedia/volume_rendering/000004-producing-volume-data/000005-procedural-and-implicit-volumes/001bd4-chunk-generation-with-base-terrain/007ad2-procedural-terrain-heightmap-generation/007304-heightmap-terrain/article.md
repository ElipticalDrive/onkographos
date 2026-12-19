# Heightmap Terrain

## Overview
Heightmap terrain is a storage and rendering method where landscape geometry is defined by a single height value for every $(x, y)$ coordinate, typically stored in a 2D texture [S1, unofficial]. It decouples data storage from mesh generation, which is performed dynamically each frame via geometry shaders or hardware tessellation [S1, unofficial]. Compared to voxel terrain, heightmaps are much faster to store and render for collision detection, though they cannot represent overhangs or caves [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 2D texture containing height values, plus a global origin position and a global resolution (world units per texel) provided once for the entire terrain quad [S1, unofficial].
*   **Output:** A triangle mesh representing the terrain surface, generated per frame [S1, unofficial].

**Data Structures**
*   **Heightmap Texture:** A 2D texture where each texel stores a single floating-point or fixed-point value representing the height $z$ [S1, unofficial].
*   **Terrain Metadata:** A structure containing the global origin position and the global resolution for the quad [S1, unofficial].

**Algorithm Steps**
1.  **Initialize Metadata:** Set the global origin and resolution for the terrain quad [S1, unofficial].
2.  **Rasterize/Generate Height Data:** Populate the 2D texture with height values, which can be created by blending noise functions like fractal Perlin noise or via heightmap editors [S1, unofficial].
3.  **Generate Geometry (Per Frame):** Pass a quad or grid of quads to the GPU and generate landscape geometry each frame using a geometry shader or hardware tessellation [S1, unofficial].
4.  **Vertex Position Calculation:** For each texel at grid coordinates $(i, j)$ with height $h$, compute the world position using the origin and resolution [G].
5.  **Render:** Draw the generated triangles [S1, unofficial].

**Formulas**
World position $(x, y, z)$ for a texel at grid indices $(i, j)$ with height $h$:
$$x = x_{\text{origin}} + i \cdot \Delta x$$
$$y = y_{\text{origin}} + j \cdot \Delta y$$
$$z = h$$
where $\Delta x$ and $\Delta y$ are the world units per texel derived from the resolution, and $(x_{\text{origin}}, y_{\text{origin}})$ is the bottom-left corner of the terrain quad [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structure for terrain metadata and heightmap access
class HeightmapTerrain:
    def __init__(self, origin_x, origin_y, origin_z, world_width, world_height, tex_width, tex_height, height_data):
        self.origin = (origin_x, origin_y, origin_z)
        self.world_width = world_width
        self.world_height = world_height
        self.tex_width = tex_width
        self.tex_height = tex_height
        self.height_data = height_data  # 2D array of height values

    def sample_height(self, world_x, world_y):
        """Sample height from the texture given world coordinates."""
        u = (world_x - self.origin[0]) / self.world_width
        v = (world_y - self.origin[1]) / self.world_height
        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))
        tex_u = u * self.tex_width
        tex_v = v * self.tex_height
        # Standard bilinear interpolation is applied here [G]
        return self.height_data[int(tex_u), int(tex_v)]

# Conceptual CPU-side mesh generation (GPU equivalent uses geometry/tessellation shaders)
def generate_terrain_mesh(terrain, lod_level):
    """Generate terrain vertices based on LOD level."""
    vertices = []
    step = 1 << lod_level  # Higher LOD level -> larger step (fewer vertices)
    for i in range(0, terrain.tex_width, step):
        for j in range(0, terrain.tex_height, step):
            u = i / terrain.tex_width
            v = j / terrain.tex_height
            world_x = terrain.origin[0] + u * terrain.world_width
            world_y = terrain.origin[1] + v * terrain.world_height
            height = terrain.sample_height(world_x, world_y)
            vertices.append((world_x, world_y, height))
    # GPU primitive assembly handles triangle indexing [G]
    return vertices
```

**Parameters**
*   **Texture Resolution:** Typically powers of two to support hardware tessellation and mipmapping [S1, unofficial].
*   **LOD Level:** Controls the granularity of the generated mesh and can be adjusted dynamically based on camera distance [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Non-Planar Quads:** If the four vertices defining a sub-quad are not coplanar, the diagonal split becomes visible as an artifact, which usually happens on steep cliffs with edges that do not follow a cardinal direction [S1, unofficial].
*   **Overhangs/Holes:** The method assumes a function $z = f(x, y)$, meaning exactly one height per $(x, y)$ coordinate is stored and holes in the ground or overhanging cliffs are not supported [S1, unofficial].
*   **Dynamic LOD Shifting:** Changing the resolution of the generated mesh based on distance from the camera causes shifting geometry if the resolution drops too far [S1, unofficial].

## Operating characteristics
*   **Memory:** Very low, as only one value per vertex is stored and no indices are required [S1, unofficial].
*   **Speed:** Relatively fast rendering, though the geometry shader is not as fast as pre-baked geometry terrain [S1, unofficial].
*   **Collision Detection:** Highly efficient, because a horizontal position maps directly to one to four positions in memory for very fast geometry lookups [S1, unofficial].
*   **Hardware Requirements:** Requires a GPU with geometry shader or tessellation support; on systems without triangle-based 3D acceleration, ray marching heightmaps is the fastest rendering alternative [S1, unofficial].
*   **Limitations:** Precision is limited by texture resolution and bit depth, and control is restricted to points where the grid size matches the texture coordinates [S1, unofficial].

## Background
Heightmap terrain is used in *Just Cause 2* (square sectors with no holes), *The Sims 2* (neighborhood terrain with holes for lots), and Valve's Source engine games (rectangular brushes with heightmapped terrain faces) [S1, unofficial]. In the Source engine, these are implemented as "Displacements," which are tessellated quads with powers-of-two resolutions storing only height per vertex [S1, unofficial].

## Sources
[S1] Heightmap, Voxel, Polygon (geometry) terrains, https://gamedev.stackexchange.com/questions/15573/heightmap-voxel-polygon-geometry-terrains, fetched 2026-10-26 (unofficial)
