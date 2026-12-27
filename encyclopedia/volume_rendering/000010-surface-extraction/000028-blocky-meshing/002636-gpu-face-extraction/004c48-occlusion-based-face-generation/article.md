# Occlusion-Based Face Generation

Also called: Cap Faces, Greedy Chunk Meshing, Greedy Voxel Face Generation

## Overview
Occlusion-Based Face Generation extracts surface geometry from a 3D voxel grid by generating face primitives only for voxel sides that are not occluded by adjacent voxels [S1, unofficial]. It converts dense voxel data into a sparse set of visible quads to reduce vertex count compared to naive voxel rendering [G]. It differs from [Validator Reference Face Reconstruction](3794-validator-reference-face-reconstruction.md) by focusing on real-time extraction with explicit occlusion culling rather than correctness verification [G]. It shares the "Cap Faces" alias with a visualization option in UCSF ChimeraX that covers exposed box faces where high values would be exposed [S2].

## How it works
**Inputs:**
- A voxel chunk containing voxel data (binary mask or multi-state) [S1, unofficial][S3, unofficial].
- Occlusion data indicating which sides of each voxel are blocked by neighbors [S1, unofficial].
- Soft light data providing illumination values per voxel and side [S1, unofficial].

**Outputs:**
- A packed buffer of face primitives stored as a flat array of floats [S3, unofficial].

**Data Structures:**
- **Face Buffer Layout:** 7 floats per face entry [S3, unofficial]:
  - Indices 0-2: Position $(x, y, z)$ of the face [S3, unofficial].
  - Indices 3-4: Size $(width, height)$ of the face quad [S3, unofficial].
  - Index 5: Face ID (side identifier) [S3, unofficial].
  - Index 6: Block ID (mask value minus 1) [S3, unofficial].

**Algorithm Steps:**
1. **Initialize Face Buffer:** Create a dynamic array for faces with a capacity estimation to avoid reallocation. The estimation is calculated as `(Chunk::BUFFER_SIZE * voxel::SIDE_COUNT) / 2` [S1, unofficial].
2. **Iterate Voxels:** Loop through every voxel in the chunk [S1, unofficial].
3. **Skip Empty Voxels:** If the voxel has no data or kind, skip to the next voxel [S1, unofficial].
4. **Retrieve Data:** Get the occlusion status and soft light data for the current voxel [S1, unofficial].
5. **Iterate Sides:** For each of the 6 face normals:
   - **Check Occlusion:** If the side is occluded by an adjacent voxel, skip this side [S1, unofficial].
   - **Calculate Position:** Determine the face position using the voxel iterator `it` and direction vectors `du`, `dv`. For BACK/LEFT/BOTTOM sides, `pos = it`. For TOP, `pos = it + du + dv`. For FRONT/RIGHT, `pos = it`. In alternative branches, BACK/LEFT/BOTTOM may use `pos = it + du` and TOP may use `pos = it + du + dv` [S3, unofficial].
   - **Calculate Size:** Determine width and height. If the dimension $d \neq 2$, swap $h$ and $w$ [S3, unofficial].
   - **Generate Face:** Create a face record with position, size, side identifier, block kind, and light value from soft light storage [S1, unofficial][S3, unofficial].
   - **Push to Buffer:** Add the face record to the face vector [S1, unofficial].
6. **Reset/Mark Processed:** After processing a direction, decrement the iterator `--it[d]` and zero out the processed mask region for width $w$ and height $h$ using stride `chunkSz[u]` to prevent double-counting [S3, unofficial]. Increment counters `i += w` and `n += w` [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_faces(chunk, voxel_data, occlusion_data, soft_light_data):
    SIDE_COUNT = 6
    CHUNK_SIZE = chunk.width * chunk.height * chunk.depth
    FACES_ESTIMATION = (CHUNK_SIZE * SIDE_COUNT) // 2
    
    faces = []
    # Capacity estimation avoids reallocation [S1, unofficial]
    
    for voxel in chunk.voxels():
        kind = voxel_data.get_kind(voxel)
        if kind is None:
            continue
            
        occlusion = occlusion_data.get(voxel)
        voxel_soft_light = soft_light_data.get(voxel)
        
        for side in voxel.SIDES:
            if occlusion.is_occluded(side):
                continue
                
            # Calculate position based on side direction [S3, unofficial]
            if side in (BACK, LEFT, BOTTOM):
                pos = voxel.pos
            elif side == TOP:
                pos = voxel.pos + chunk.du + chunk.dv
            else: # FRONT, RIGHT
                pos = voxel.pos
                
            # Calculate size, swapping h and w if dimension d != 2 [S3, unofficial]
            if chunk.d != 2:
                size = (chunk.h, chunk.w)
            else:
                size = (chunk.w, chunk.h)
                
            face = {
                'position': pos,
                'size': size,
                'faceId': side,
                'blockId': kind - 1
            }
            face['light'] = voxel_soft_light.get(side)
            faces.append(face)
            
        # Reset iterator and zero processed mask region [S3, unofficial]
        voxel.iterator.d -= 1
        for k in range(chunk.w):
            for l in range(chunk.h):
                idx = voxel.iterator.n + k + l * chunk.stride
                voxel.mask[idx] = 0
        voxel.iterator.i += chunk.w
        voxel.iterator.n += chunk.w
        
    return faces
```

**Parameters:**
- `FACES_ESTIMATION`: Capacity hint for the face buffer. Typical value: `(Chunk::BUFFER_SIZE * voxel::SIDE_COUNT) / 2` [S1, unofficial].
- `rowSize`: Number of floats per face vertex, fixed at 7 [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Occlusion Logic:** Incorrect occlusion checks can lead to holes in the mesh or unnecessary faces [G].
- **Boundary Conditions:** Voxels on the chunk boundary must handle neighbors outside the chunk (treat as empty or use halo voxels) [G].
- **Precision:** Floating-point positions should be consistent to avoid gaps between adjacent faces [G].
- **Memory:** Without capacity estimation, frequent reallocations can degrade performance [G].

## Subtopics

### [Voxel Face Extraction](14112-voxel-face-extraction.md)
A specific implementation of Occlusion-Based Face Generation that uses explicit axis-aligned shifts and boundary conditions to determine visibility without ray casting. It operates on a per-chunk basis, iterating through defined face normals to compute a boolean mask of exposed voxels. Choose this when you need a straightforward, GPU-friendly extraction method for voxel chunks.

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of voxels in the chunk, as each voxel is visited once and up to 6 sides are checked [G].
- **Memory Complexity:** $O(F)$, where $F$ is the number of exposed faces, since the buffer size scales with the surface area of the voxel data [G].
- **Performance:** Efficient for sparse voxel data where the surface area is much smaller than the volume [G]. Performance degrades if the voxel data is dense, as nearly all faces are generated [G].
- **Strengths:** Simple to implement, low memory overhead for sparse data, and easy to parallelize [G].
- **Limitations:** Does not handle transparency or complex lighting natively, requiring additional passes [G]. May generate more faces than necessary if occlusion culling is not optimized [G].
- **When to Use:** Real-time voxel rendering, voxel-based games, and sparse volume visualization [G].
- **When Not to Use:** Dense volume rendering, complex lighting requirements, or when smooth surfaces are needed [G].

## Background
Occlusion-based face generation is a common technique in voxel-based games and applications [G]. It is closely related to "Greedy Meshing" or "Greedy Chunk Meshing" algorithms used to compress voxel data into fewer quads [G]. The term "Cap Faces" is also used in visualization tools like UCSF ChimeraX to describe covering exposed faces of volume data [S2]. The algorithm is fundamental to efficient voxel rendering, allowing for the display of large voxel worlds with manageable vertex counts [G].

## Sources
[S1] afonsolage/projekto, https://github.com/afonsolage/projekto, fetched 2026-10-27 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S3] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
