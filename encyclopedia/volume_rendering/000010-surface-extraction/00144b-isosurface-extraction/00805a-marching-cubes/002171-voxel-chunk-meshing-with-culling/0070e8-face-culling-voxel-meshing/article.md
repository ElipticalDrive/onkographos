# Face Culling Voxel Meshing

Also called: Adjacent Face Culling, Naive Voxel Meshing with Culling, Non-greedy meshing, Per-face meshing, Simple face meshing, Voxel Chunk Mesh Generation with Face Culling, Voxel Mesh Generation with Face Culling

## Overview
Face Culling Voxel Meshing is a surface extraction technique that generates a triangle mesh for a 3D voxel chunk by iterating through every voxel and emitting a quad only for faces adjacent to empty space or non-solid materials [S1, unofficial][S2, unofficial][S12, unofficial]. It solves the problem of rendering invisible internal faces by culling geometry where a solid voxel touches another solid voxel [S2, unofficial][S13, unofficial]. Unlike [Greedy Meshing](3670-gpu-voxel-mesh-generation.md), which merges adjacent coplanar quads into larger rectangles, Face Culling emits one unit quad per exposed face, resulting in a higher vertex count but significantly faster generation time [S9, unofficial][S10][S12, unofficial]. It differs from [Naive Voxel Meshing](2376-naive-voxel-meshing.md) by explicitly checking neighbors to hide internal faces, whereas Naive Meshing emits all 6 faces per voxel regardless of occlusion [S3, unofficial].

## How it works
Builds on [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md). The algorithm iterates through each voxel $(x, y, z)$ in the chunk [S2, unofficial][S11, unofficial]. For every solid voxel (material ID $\neq 0$), it checks the six adjacent neighbors along the $\pm X, \pm Y, \pm Z$ axes [S2, unofficial][S13, unofficial]. A face is exposed and generated if and only if the neighbor in that direction is empty (material ID $0$) [S3, unofficial][S13, unofficial]. If the neighbor is solid, the face is internal and culled [S2, unofficial].

Boundary conditions are handled via a `boundary_policy` parameter [S3, unofficial]. When a neighbor coordinate falls outside the chunk bounds, the policy determines the neighbor's material:
*   **"air"**: The neighbor is treated as empty ($0$), exposing the face [S3, unofficial].
*   **"solid"**: The neighbor is treated as solid (non-zero), culling the face [S3, unofficial].

The output is a list of `Quad` objects, where each quad represents a single unit face ($1 \times 1$) [S2, unofficial][S12, unofficial]. Each quad is defined by:
*   `axis`: The normal axis ($0=\text{X}, 1=\text{Y}, 2=\text{Z}$) [S3, unofficial].
*   `dir`: The direction sign ($+1$ for positive axis, $-1$ for negative axis) [S3, unofficial].
*   `slice`: The integer coordinate along the `axis` where the face lies [S3, unofficial].
*   `u, v`: The starting coordinates on the plane's local axes [S3, unofficial].
*   `w, h`: Width and height of the quad (always $1$ for this method) [S2, unofficial][S12, unofficial].
*   `material`: The ID of the voxel material [S3, unofficial].

The local axes $u$ and $v$ for a given `axis` are determined by:
$$ u = (\text{axis} + 1) \pmod 3 $$
$$ v = (\text{axis} + 2) \pmod 3 $$
This order ensures the cross product $\hat{u} \times \hat{v}$ results in $+\hat{\text{axis}}$ [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def face_culling_meshing(chunk_data, width, height, depth, boundary_policy="air"):
    """
    Generates a list of quads for a voxel chunk using face culling.
    
    Args:
        chunk_data: 3D array or hash map of voxel material IDs. 
                    0 = empty, >0 = solid.
        width, height, depth: Dimensions of the chunk.
        boundary_policy: "air" (outside is empty) or "solid" (outside is solid).
        
    Returns:
        List of Quad dictionaries.
    """
    quads = []
    
    # Helper to get voxel material, handling boundaries
    def get_voxel(x, y, z):
        if x < 0 or x >= width or y < 0 or y >= height or z < 0 or z >= depth:
            return 0 if boundary_policy == "air" else 1
        return chunk_data[x][y][z]

    # Iterate through every voxel in the chunk
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                material = get_voxel(x, y, z)
                if material == 0:
                    continue
                
                # Check all 6 faces
                for axis in range(3):
                    for dir in [1, -1]:
                        # Calculate neighbor coordinate
                        nx, ny, nz = x, y, z
                        if axis == 0: nx += dir
                        elif axis == 1: ny += dir
                        else: nz += dir
                        
                        neighbor_material = get_voxel(nx, ny, nz)
                        
                        # If neighbor is empty (0), the face is exposed
                        if neighbor_material == 0:
                            # Determine slice position (plane coordinate)
                            current_pos = x if axis == 0 else (y if axis == 1 else z)
                            slice_coord = current_pos + (1 if dir == 1 else 0)
                            
                            # Determine local u, v coordinates
                            u_axis = (axis + 1) % 3
                            v_axis = (axis + 2) % 3
                            
                            u_coord = x if u_axis == 0 else (y if u_axis == 1 else z)
                            v_coord = x if v_axis == 0 else (y if v_axis == 1 else z)
                            
                            # Create Quad
                            quad = {
                                "axis": axis,
                                "dir": dir,
                                "slice": slice_coord,
                                "u": u_coord,
                                "v": v_coord,
                                "w": 1,
                                "h": 1,
                                "material": material
                            }
                            quads.append(quad)
                            
    return quads
```

### Parameters and Edge Cases
*   **Boundary Policy**: The `boundary_policy` parameter is critical for chunked worlds [S3, unofficial]. If set to "air", the outer surface of a chunk is always rendered, which can cause double-sided walls if adjacent chunks are not synchronized or if the world is not fully populated [S3, unofficial]. If set to "solid", the outer surface is hidden, requiring the renderer to handle adjacent chunks correctly to avoid gaps [S3, unofficial].
*   **Transparency**: The basic algorithm assumes opaque voxels and uses `neighbor_material == 0` to determine exposure. Source [S9, unofficial] notes that for transparency, this logic must be adapted to check material properties (e.g., emitting faces between opaque and translucent voxels), though a full implementation is noted as a TODO in that source [S9, unofficial][S11, unofficial].
*   **Precision**: Coordinates are integers. No floating-point precision issues arise during face determination [G]. Vertex positions are derived from these integers, ensuring exact alignment [G].

## Subtopics

### [Culled Voxel Meshing](2392-culled-voxel-meshing.md)
Culled Voxel Meshing generates a single mesh for a voxel chunk by omitting faces shared between adjacent solid voxels. It differs from its parent [Face Culling Voxel Meshing](2268-face-culling-voxel-meshing.md) by explicitly handling chunk boundaries via a `BoundaryPolicy` parameter, and from [Greedy Meshing](3670-gpu-voxel-mesh-generation.md) by emitting individual unit quads rather than merging coplanar faces.

### [GPU Voxel Mesh Generation](3670-gpu-voxel-mesh-generation.md)
A GPU-based surface extraction technique that generates triangle meshes from voxel data by processing 2D slices along X, Y, and Z axes using compute shaders, outputting vertices, indices, and packed face data. It converts a 3D voxel grid into a triangle mesh by identifying exposed faces of active voxels and generating geometry for each face entirely on the GPU, avoiding CPU readback. Unlike [Face Culling Voxel Meshing](2268-face-culling-voxel-meshing.md) which produces a single quad per visible face, this method generates a full triangle mesh suitable for standard rendering pipelines while maintaining high performance through indirect procedural drawing.

### [Voxel Visibility Map Computation](4046-voxel-visibility-map-computation.md)
Voxel Visibility Map Computation determines which faces of solid voxels within a chunk are visible by checking the transparency of adjacent voxels and boundary conditions, producing a 3D map of visible face flags. It differs from its sibling [Face Culling Voxel Meshing](2268-face-culling-voxel-meshing.md) by explicitly generating a pre-computed visibility map data structure that decouples face determination from mesh assembly, allowing downstream optimizers to operate on a unified visibility state.

## Operating characteristics
*   **Time Complexity**: $O(N)$, where $N$ is the total number of voxels in the chunk ($W \times H \times D$) [S2, unofficial]. Each voxel is visited once, and 6 neighbor checks are performed [S2, unofficial].
*   **Memory Complexity**: $O(F)$, where $F$ is the number of exposed faces [G]. In the worst case (isolated voxels), $F = 6N$ [G].
*   **Performance**: On a single core of a 2.5 GHz Intel Core i7, this method can generate approximately 40 million quads per second [S9, unofficial][S10]. It is significantly faster than greedy meshing, which takes about 3 times longer to merge faces [S10].
*   **Rendering Overhead**: While generation is fast, the resulting mesh has more vertices and draw calls than greedy meshing [S9, unofficial][S10]. In a 128x32x32 chunk, simple face meshing can generate up to 18,432 draw calls if not batched, taking ~30-40 ms per frame for rendering [S1, unofficial]. This time is constant regardless of chunk size scaling if the number of exposed faces remains similar [S1, unofficial].
*   **Strengths**: Extremely fast generation time; simple implementation; low memory overhead for the meshing process itself; suitable for dynamic worlds where chunks change frequently [S9, unofficial][S10].
*   **Limitations**: Higher vertex count and draw calls compared to greedy meshing; does not handle occlusion by non-adjacent geometry (only immediate neighbors) [S2, unofficial]; requires careful handling of chunk boundaries to avoid visual artifacts [S3, unofficial].
*   **When to Use**: Use when mesh generation speed is prioritized over draw call reduction, or when chunks are modified infrequently enough that per-dirty-chunk regeneration is acceptable [S2, unofficial][S9, unofficial].
*   **When Not to Use**: When draw call overhead is the bottleneck and the world is static; greedy meshing reduces draw calls significantly, though at the cost of generation time [S10][S12, unofficial].

## Background
Face Culling Voxel Meshing is a foundational technique in voxel engine development, originating from the need to optimize the rendering of voxel-based games like Minecraft [S1, unofficial][S2, unofficial]. It was widely adopted in early voxel engines to reduce the number of vertices sent to the GPU by culling faces hidden between adjacent solid blocks [S2, unofficial][S8, unofficial]. The method is often used as a baseline or "oracle" for testing more complex meshing algorithms like greedy meshing, as it produces the ground-truth geometry without merging [S12, unofficial][S13, unofficial].

## Sources
[S1] OpenGL Meshing Slower Than Not Meshing, https://stackoverflow.com/questions/66466017/opengl-meshing-slower-than-not-meshing, fetched 2026-10-26 (unofficial)
[S2] Manual occlusion culling with glDrawElements, https://gamedev.stackexchange.com/questions/77969/manual-occlusion-culling-with-gldrawelements, fetched 2026-10-26 (unofficial)
[S3] m2-md/voxel-greedy-meshing-typescript, https://github.com/m2-md/voxel-greedy-meshing-typescript, fetched 2026-10-26 (unofficial)
[S4] nustxujun/AfterHumanDeclined, https://github.com/nustxujun/AfterHumanDeclined, fetched 2026-10-26 (unofficial)
[S8] scarlyle0/voxel-compare, https://github.com/scarlyle0/voxel-compare, fetched 2026-10-27 (unofficial)
[S9] GitHub - bonsairobo/block-mesh-rs: Generate voxel block meshes in Rust ..., https://github.com/bonsairobo/block-mesh-rs, fetched 2026-10-27 (unofficial)
[S10] block_mesh - Rust - Docs.rs, https://docs.rs/block-mesh/latest/block_mesh/, fetched 2026-10-27
[S11] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
[S12] nerima-games/mc-meshing, https://github.com/nerima-games/mc-meshing, fetched 2026-10-28 (unofficial)
[S13] Face Culling for Voxel Cubes and Partial Shapes, https://ogyrecdev.github.io/posts/face-culling/, fetched 2026-10-28 (unofficial)
