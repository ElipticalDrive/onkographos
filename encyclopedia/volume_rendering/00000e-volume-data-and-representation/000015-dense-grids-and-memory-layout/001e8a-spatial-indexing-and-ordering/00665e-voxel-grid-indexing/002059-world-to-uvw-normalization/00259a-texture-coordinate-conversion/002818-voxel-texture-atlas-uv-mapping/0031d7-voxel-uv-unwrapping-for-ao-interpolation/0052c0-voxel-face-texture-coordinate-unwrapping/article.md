# Voxel Face Texture Coordinate Unwrapping
Also called: Cube Face Texture Coordinate Unwrapping, Voxel Shader Texturing

## Overview
This method computes 2D texture coordinates for a voxel/cube grid based on vertex position and normal, handling face selection and coordinate mapping [S2, unofficial]. It maps world-space vertices to a tiled texture atlas by determining which block face a vertex lies on and unwrapping its local offset into UV space [S1, unofficial].

## How it works
**Inputs:**
- `vertPosition`: World-space position of the vertex ($\mathbb{R}^3$) [S2, unofficial].
- `vertNormal`: Normal vector of the face/vertex ($\mathbb{R}^3$, normalized) [S2, unofficial].
- `tileCoord`: Integer tile index on the texture atlas ($\mathbb{Z}^2$) [S2, unofficial].

**Outputs:**
- `texcoord`: Final 2D texture coordinate ($\mathbb{R}^2$) [S2, unofficial].

**Data Structures:**
- `loc`: Integer block location ($\mathbb{Z}^3$) [S2, unofficial].
- `off`: Local offset within the block, normalized to $[0,1]$ ($\mathbb{R}^3$) [S2, unofficial].
- `texcoordOff`: Offset within the specific face tile ($\mathbb{R}^2$) [S2, unofficial].

**Parameters:**
- `epsilon`: Small constant for floating-point precision, $0.00001$ [S2, unofficial].
- `BLOCK_SIZE`: Size of a voxel block in world units, $3.0$ [S2, unofficial].
- `ATLAS_SCALE`: Final UV division factor, $16.0$ [S2, unofficial].

**Steps:**

1. **Calculate Block Location:** Determine which block the vertex belongs to [S2, unofficial].
   $$ loc = \left( \text{int}\left(\frac{vertPosition.x}{3.0} + \epsilon\right), \text{int}\left(\frac{vertPosition.y}{3.0} + \epsilon\right), \text{int}\left(\frac{vertPosition.z}{3.0} + \epsilon\right) \right) $$
   [S2, unofficial]

2. **Calculate Local Offset:** Determine the position within the block, normalized to $[0,1]$ [S2, unofficial].
   $$ off = \left( \frac{(vertPosition.x + \epsilon) \bmod 3.0}{3.0}, \frac{(vertPosition.y + \epsilon) \bmod 3.0}{3.0}, \frac{(vertPosition.z + \epsilon) \bmod 3.0}{3.0} \right) $$
   [S2, unofficial]

3. **Initialize Face Offset:** Set the face offset to zero [S2, unofficial].
   $$ texcoordOff = (0, 0) $$
   [S2, unofficial]

4. **Select Face and Map Coordinates:** Determine the face based on which component of `off` is smallest, then map coordinates based on the normal direction [S2, unofficial].
   - **If** $off.x \le \epsilon$:
     - If $vertNormal.x < -0.5$:
       $$ texcoordOff.x = off.z, \quad texcoordOff.y = off.y $$
     - Else:
       $$ texcoordOff.x = 1.0 - off.z, \quad texcoordOff.y = off.y $$
   - **Else If** $off.y \le \epsilon$:
     - If $vertNormal.y > 0.5$:
       $$ texcoordOff.x = off.z, \quad texcoordOff.y = off.x $$
     - Else:
       $$ texcoordOff.x = 1.0 - off.z, \quad texcoordOff.y = off.x $$
   - **Else If** $off.z \le \epsilon$:
     - If $vertNormal.z > 0.5$:
       $$ texcoordOff.x = off.x, \quad texcoordOff.y = off.y $$
     - Else:
       $$ texcoordOff.x = 1.0 - off.x, \quad texcoordOff.y = off.y $$
   [S2, unofficial]

5. **Compute Final Texture Coordinate:** Combine the tile offset with the face offset and scale to atlas space [S2, unofficial].
   $$ texcoord = \frac{tileCoord + texcoordOff}{16.0} $$
   Invert Y to match standard texture coordinate systems [S2, unofficial].
   $$ texcoord.y = 1.0 - texcoord.y $$
   [S2, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_face_uv_unwrap(vert_position, vert_normal, tile_coord, epsilon=1e-5, block_size=3.0, atlas_scale=16.0):
    # Step 1: Calculate integer block location
    loc_x = int((vert_position[0] / block_size) + epsilon)
    loc_y = int((vert_position[1] / block_size) + epsilon)
    loc_z = int((vert_position[2] / block_size) + epsilon)
    
    # Step 2: Calculate local offset within block
    off_x = ((vert_position[0] + epsilon) % block_size) / block_size
    off_y = ((vert_position[1] + epsilon) % block_size) / block_size
    off_z = ((vert_position[2] + epsilon) % block_size) / block_size
    
    # Step 3: Initialize texcoordOff
    texcoord_off = [0.0, 0.0]
    
    # Step 4: Determine face and map coordinates
    if off_x <= epsilon:
        if vert_normal[0] < -0.5:
            texcoord_off[0] = off_z
            texcoord_off[1] = off_y
        else:
            texcoord_off[0] = 1.0 - off_z
            texcoord_off[1] = off_y
    elif off_y <= epsilon:
        if vert_normal[1] > 0.5:
            texcoord_off[0] = off_z
            texcoord_off[1] = off_x
        else:
            texcoord_off[0] = 1.0 - off_z
            texcoord_off[1] = off_x
    elif off_z <= epsilon:
        if vert_normal[2] > 0.5:
            texcoord_off[0] = off_x
            texcoord_off[1] = off_y
        else:
            texcoord_off[0] = 1.0 - off_x
            texcoord_off[1] = off_y
    else:
        # Sources do not specify behavior when vertex is not near any face boundary.
        texcoord_off = [0.0, 0.0]

    # Step 5: Compute final texcoord
    texcoord_x = (tile_coord[0] + texcoord_off[0]) / atlas_scale
    texcoord_y = (tile_coord[1] + texcoord_off[1]) / atlas_scale
    
    # Invert Y
    texcoord_y = 1.0 - texcoord_y
    
    return [texcoord_x, texcoord_y]
```

## Subtopics

### Decal Warping
A technique to stamp SVG paths onto voxel faces by warping path coordinates via bilinear interpolation onto the projected face quad, ensuring perspective-correct rendering without affine approximation [S3, unofficial]. Decals are defined as `<path>` elements in a 0–1 unit coordinate space and referenced by name in face style configuration [S3, unofficial]. Every path coordinate is warped via bilinear interpolation onto the projected face quad [S3, unofficial]. Use `vector-effect="non-scaling-stroke"` in SVG path definitions to ensure uniform stroke widths across faces [S3, unofficial]. Arcs in SVG paths must be automatically converted to cubic beziers before warping [S3, unofficial]. Decals are not clipped by occlusion culling; partially occluded faces render decals at full size, relying on the painter's algorithm (back-to-front rendering) to hide overflow, though this may be visible with transparent occluders [S3, unofficial].

### Ambient Occlusion UV Mapping for Voxels
Computes and assigns tile-based ambient occlusion UV coordinates to the four vertices of a voxel face based on neighboring voxel occupancy [S4, unofficial]. Call `getAOTile(voxels, pos, dir)` to retrieve an AO tile for the face [S4, unofficial]. If a tile exists, set `uv2` for the four face vertices using `uvStart` and `uvEnd` coordinates: v0=(end.x, start.y), v1=(start.x, start.y), v2=(start.x, end.y), v3=(end.x, end.y) [S4, unofficial]. If no tile exists, set all four `uv2` coordinates to `(-1f, -1f)` [S4, unofficial]. Missing AO tile data results in invalid UVs `(-1f, -1f)`, which must be handled by the shader to avoid sampling errors or visual artifacts [S4, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance with hardware, resolution and scene: Not given in the sources.
Scaling: The method applies fixed scaling factors ($/3.0$ for block normalization and $/16.0$ for atlas normalization) [S2, unofficial]. Algorithmic scaling behavior is not given in the sources.
Strengths and limitations: Not given in the sources.
When to use it and when not: Not given in the sources.

## Background
This method originates from the `cubes` demo in the JMonkeyEngine (JME3) framework [S2, unofficial]. A spatial shader variant textures voxel meshes using a texture atlas, selecting cells based on a block ID passed via vertex color and face orientation via normal [S1, unofficial].

## Sources
[S1] gera310/Godot4.6-voxel-with-Csharp-and-GDScript, https://github.com/gera310/Godot4.6-voxel-with-Csharp-and-GDScript, fetched 2026-10-26 (unofficial)
[S2] destroflyer/cubes, https://github.com/destroflyer/cubes, fetched 2026-10-26 (unofficial)
[S3] meodai/heerich, https://github.com/meodai/heerich, fetched 2026-10-26 (unofficial)
[S4] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
