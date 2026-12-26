# Smooth Vertex Lighting with Ambient Occlusion Effect

Also called: Mock Ambient Occlusion via Vertex Light Averaging, Smooth Ambient Occlusion / Soft Vertex Lighting, Smooth Lighting Calculation, Smooth Vertex Lighting

## Overview
This method calculates the lighting value for a specific vertex of a polygon mesh generated from voxel data by averaging the light intensities of surrounding voxel cells, thereby implementing both smooth shading and a mock ambient occlusion effect [S1, unofficial][S2, unofficial][S3, unofficial]. It solves the problem of blocky, discontinuous lighting on voxel surfaces by ensuring smooth transitions between light and dark areas, while naturally darkening concave regions to simulate self-shadowing without the computational cost of ray casting [S2, unofficial][S3, unofficial]. Unlike standard ambient occlusion which requires ray casting to determine self-shadowing, this technique achieves a similar darkening effect in concave areas as a side effect of averaging surrounding voxel light values [S2, unofficial]. It builds on [Vertex Ambient Occlusion Approximation](6623-vertex-ambient-occlusion-approximation.md) and differs from [Blocky Ambient Occlusion Derivation](17649-blocky-ambient-occlusion-derivation.md) by sampling four surrounding cells per vertex rather than using discrete blocky weights.

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel chunk containing light values for each voxel cell, and the geometry of a polygon mesh being generated from the voxel data [S2, unofficial]. Specifically, for each vertex of a face, the method requires the light values of the four voxel cells surrounding that vertex in the direction of the voxel face normal [S2, unofficial].
*   **Output:** A `float32` lighting value for each vertex of the mesh, stored in a `soft_vertex_light` array [S1, unofficial].

**Data Structures:**
*   `NEIGHBOR_VERTEX_LOOKUP`: A 3D lookup table mapping `[Side][Vertex][NeighborIndex]` to an index in the `neighbors` array [S1, unofficial]. Dimensions: `[[[usize; 4]; 4]; 6]` [S1, unofficial]. `Side` is index 0-5 representing the 6 faces of a voxel [S1, unofficial]. `Vertex` is index 0-3 representing the 4 vertices of the face [S1, unofficial]. `NeighborIndex` is index 0-3 representing the 4 neighbor positions relevant to a vertex: `side` (direct), `side1`, `side2`, and `corner` [S1, unofficial]. The indices refer to positions in the 26-element `neighbors` array returned by `gather_neighborhood_light` [S1, unofficial].
*   `neighbors`: An array of 26 elements containing the light values of the surrounding voxel cells [S1, unofficial].

**Parameters:**
*   `VERTEX`: A constant generic parameter (0-3) identifying which of the 4 vertices of the face to calculate [S1, unofficial].
*   `NEIGHBOR_VERTEX_COUNT`: A constant equal to 4, representing the number of neighbor positions sampled per vertex [S1, unofficial].
*   Weight Multiplier: A value of 3 applied to the light/shadow value of the cube side faces relative to the surrounding light/shadow values during averaging [S3, unofficial].

**Steps:**
1.  For each vertex of a polygon mesh generated from voxel data, identify the four voxel cells surrounding the vertex in the direction of the voxel face normal [S2, unofficial].
2.  Retrieve the pre-calculated light value for each of the four surrounding voxel cells using the `NEIGHBOR_VERTEX_LOOKUP` table to map side, vertex, and neighbor indices to the `neighbors` array [S1, unofficial].
3.  If any neighbor lookup returns `None`, default its value to 0 [S1, unofficial].
4.  Compute the final vertex light value by averaging the four sampled light values, applying a weight multiplier of 3 to the facing side value [S3, unofficial].
5.  Apply the calculated light value to the vertex of the polygon mesh [S2, unofficial].

**Formula:**
The final vertex light value is calculated by averaging the light intensities of the four surrounding voxel cells [S2, unofficial]. The base formula is:
$$
\text{Result} = \frac{\text{side} + \text{side1} + \text{side2} + \text{corner}}{4.0}
$$
Where:
*   `side`: The light value of the voxel cell directly adjacent to the vertex in the direction of the face normal.
*   `side1`: The light value of the voxel cell adjacent to the vertex in one lateral direction.
*   `side2`: The light value of the voxel cell adjacent to the vertex in the other lateral direction.
*   `corner`: The light value of the voxel cell diagonally adjacent to the vertex.
To tune the effect and maintain acceptable distant terrain appearance and light blending, the facing side value is weighted three times higher, modifying the formula to:
$$
\text{Result} = \frac{\text{side} \times 3 + \text{side1} + \text{side2} + \text{corner}}{6.0}
$$
This weight balances the direct face lighting with surrounding values to maintain acceptable distant terrain appearance and light blending [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed lookup table mapping [Side][Vertex][NeighborIndex] to index in the 26-element neighbors array.
# Dimensions: 6 sides, 4 vertices per side, 4 neighbor indices per vertex.
# Exact indices depend on neighbor traversal order but must map to the 26-element array.
NEIGHBOR_VERTEX_LOOKUP = [
    [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]] for _ in range(6)
]

def gather_neighborhood_light(voxel_pos: tuple, chunk_size: tuple, light_grid: dict) -> list:
    """Gathers light values from the 26 surrounding voxels."""
    neighbors = []
    x, y, z = voxel_pos
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < chunk_size[0] and 0 <= ny < chunk_size[1] and 0 <= nz < chunk_size[2]:
                    neighbors.append(light_grid.get((nx, ny, nz), 0.0))
                else:
                    neighbors.append(0.0)
    return neighbors

def smooth_ambient_occlusion(neighbors: list, side: int, vertex: int) -> float:
    side_idx = NEIGHBOR_VERTEX_LOOKUP[side][vertex][0]
    side1_idx = NEIGHBOR_VERTEX_LOOKUP[side][vertex][1]
    side2_idx = NEIGHBOR_VERTEX_LOOKUP[side][vertex][2]
    corner_idx = NEIGHBOR_VERTEX_LOOKUP[side][vertex][3]
    
    side_val = neighbors[side_idx] if side_idx < len(neighbors) else 0.0
    side1_val = neighbors[side1_idx] if side1_idx < len(neighbors) else 0.0
    side2_val = neighbors[side2_idx] if side2_idx < len(neighbors) else 0.0
    corner_val = neighbors[corner_idx] if corner_idx < len(neighbors) else 0.0
    
    weighted_side_val = side_val * 3.0
    result = (weighted_side_val + side1_val + side2_val + corner_val) / 6.0
    return result

def generate_soft_vertex_light(chunk_voxels: list, chunk_light_values: dict, chunk_size: tuple) -> list:
    soft_light = [[[[[0.0 for _ in range(4)] for _ in range(6)] for _ in range(chunk_size[2])] for _ in range(chunk_size[1])] for _ in range(chunk_size[0])]
    
    for z in range(chunk_size[2]):
        for y in range(chunk_size[1]):
            for x in range(chunk_size[0]):
                voxel = chunk_voxels[x][y][z]
                if voxel.kind is None:
                    continue
                if voxel.is_fully_occluded():
                    continue
                
                if voxel.is_light_emitter():
                    intensity = chunk_light_values.get((x, y, z), 0.0)
                    for side in range(6):
                        for vertex in range(4):
                            soft_light[x][y][z][side][vertex] = intensity
                else:
                    neighbors = gather_neighborhood_light((x, y, z), chunk_size, chunk_light_values)
                    for side in range(6):
                        if not voxel.occlusion.is_occluded(side):
                            for vertex in range(4):
                                soft_light[x][y][z][side][vertex] = smooth_ambient_occlusion(neighbors, side, vertex)
                        else:
                            for vertex in range(4):
                                soft_light[x][y][z][side][vertex] = 0.0
    return soft_light
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** If a neighbor lookup returns `None`, its light value defaults to 0 [S1, unofficial].
*   **Direct Application Error:** Applying the voxel cell's light value directly to the vertex generates incorrect lighting because most voxels block light, resulting in a value of zero for blocked faces [S2, unofficial]. The method avoids this by sampling surrounding cells rather than the cell itself [S2, unofficial].
*   **Weight Tuning:** Tuning the weight multiplier affects light blending; reducing it too much causes lights to not blend as well [S3, unofficial]. A weight of 3 for the facing side is recommended [S3, unofficial].
*   **Distance Attenuation:** The effect requires distance attenuation to prevent it from appearing too strong at a distance [S3, unofficial]. This can be achieved by adding a faint gray fog or a shader [S3, unofficial].

## Subtopics

### Global Smooth Lighting Pass
A variant that iterates over all voxels in a chunk to compute and store soft lighting values for each face, handling light emitters and occlusion checks [S1, unofficial]. It retrieves the chunk's kind and light storage, iterates over all voxels, and for each voxel, checks if it is a light emitter [S1, unofficial]. If it is, it creates `FacesSoftLight` with uniform intensity [S1, unofficial]. If not, it gathers neighborhood light and computes `soft_vertex_light` for each of the 6 sides, storing the result in `soft_light` storage for the voxel [S1, unofficial].

## Operating characteristics
*   **Measured Performance:** The method is described as cheap to calculate because it only needs to be computed when the mesh is created [S2, unofficial].
*   **Strengths:** Provides smooth lighting transitions and a mock ambient occlusion effect without the computational cost of ray casting [S2, unofficial][S3, unofficial].
*   **Limitations:** The effect can appear too strong at a distance without distance attenuation [S3, unofficial]. Tuning the weight multiplier affects light blending; reducing it too much causes lights to not blend as well [S3, unofficial].
*   **When to Use:** When generating voxel meshes and a cheap, visually pleasing lighting effect is desired [S2, unofficial].
*   **When Not to Use:** When physically accurate ambient occlusion is required, or when the performance cost of pre-computing lighting for every voxel is unacceptable [S2, unofficial].

## Background
The method was described in the 0fps article and implemented in the Urho3D cubic voxel surfaces project [S1, unofficial][S3, unofficial]. It was discussed in a forum post by Slaihne and Teknologicus in 2011, where it was referred to as Mock Ambient Occlusion [S3, unofficial]. The technique was developed to improve the visual quality of voxel worlds by adding smooth lighting and subtle self-shadowing effects [S2, unofficial][S3, unofficial].

## Sources
[S1] afonsolage/projekto, https://github.com/afonsolage/projekto, fetched 2026-10-27 (unofficial)
[S2] Procedural Generation of Voxel Worlds with Castles, https://researchcommons.waikato.ac.nz/entities/publication/70d98783-1629-43df-9d01-b973ddbb5d75, fetched 2026-10-28 (unofficial)
[S3] Urho3D cubic voxel surfaces, https://urho3d-forum-archive.github.io/t/urho3d-cubic-voxel-surfaces/4616/, fetched 2026-10-28 (unofficial)
