# Voxel Face Culling

Also called: Bitmask Hidden-Face Culling, Exposed Face Culling, Internal Face Culling, Visible Face Culling, Voxel Face Culling & Polygon Extraction, Voxel-to-polygon conversion

## Overview
Voxel Face Culling is a surface extraction optimization that reduces rendering load by generating geometry only for voxel faces adjacent to empty space (air) or transparent blocks, thereby hiding internal faces between solid blocks [S1, S5, S8, unofficial]. It solves the problem of naively rendering all six faces of every solid voxel, which results in massive overdraw and high vertex counts [S9, S12, unofficial]. Unlike its sibling [Voxel Block Placement with Face Culling](923-voxel-block-placement-with-face-culling.md), which often relies on block placement logic, Voxel Face Culling focuses strictly on the geometric adjacency check to determine face visibility [G]. It differs from [Face Coverage Mask Culling](3397-face-coverage-mask-culling.md) by operating on individual voxel boundaries rather than aggregated coverage masks [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid (array or bitmask) where each element represents a voxel type (e.g., solid, air, transparent) [S1, S8, unofficial].
*   **Output:** A list of visible polygons (quads/triangles) or a vertex buffer containing only the exposed faces of solid voxels [S6, S9, unofficial].

**Data Structures:**
The voxel data can be represented in two primary ways, which dictate the algorithmic approach:
1.  **3D Array/Hash Table:** A 3D array `voxels[x][y][z]` storing voxel types, or a hash table mapping `Vector3` positions to voxel types [S1, S7, unofficial].
2.  **Bitmask:** A compact binary representation where each bit corresponds to a voxel in a linearized grid (e.g., row-major order). A bit value of `1` indicates a solid voxel, and `0` indicates air/transparent [S8, unofficial].

**Numbered Steps (Array-Based Approach):**
1.  Iterate through every voxel position `p` in the 3D grid [S1, S10, unofficial].
2.  If `voxels[p]` is empty (air), skip to the next position [S1, unofficial].
3.  For each of the 6 cardinal directions `dir` (Up, Down, Left, Right, Front, Back):
    a. Calculate the neighbor position `n = p + dir.vector` [S10, S11, unofficial].
    b. Check if `n` is within valid bounds [S11, unofficial].
    c. If `n` is out of bounds, or `voxels[n]` is empty/transparent, the face at `p` in direction `dir` is exposed [S1, S11, unofficial].
    d. Generate the quad geometry for this face and add it to the mesh buffer [S1, S6, unofficial].
4.  (Optional) For dynamic updates, if a voxel changes state, only re-evaluate the 6 neighbors of the changed voxel to add or remove quads, rather than rescanning the whole chunk [S1, unofficial].

**Numbered Steps (Bitmask-Based Approach):**
This method uses bitwise operations to determine visibility in bulk, avoiding per-voxel loops for neighbor checks [S8, unofficial].
1.  Represent the voxel layer (or chunk) as a bitmask `m`, where bit `i` is `1` if voxel `i` is solid, `0` otherwise [S8, unofficial].
2.  To find visible **Left** faces:
    a. Shift `m` right by 1 position: `m_right = m >> 1` (representing the neighbor to the left) [S8, unofficial].
    b. Invert the result: `~m_right` (identifying positions where the left neighbor is air) [S8, unofficial].
    c. Bitwise AND with original mask: `visible_left = m & ~m_right` [S8, unofficial].
3.  To find visible **Right** faces:
    a. Shift `m` left by 1 position: `m_left = m << 1` [S8, unofficial].
    b. Invert: `~m_left` [S8, unofficial].
    c. Bitwise AND: `visible_right = m & ~m_left` [S8, unofficial].
4.  Repeat for other axes (Up/Down, Front/Back) using appropriate shifts based on the grid's stride/width [S8, unofficial].
5.  Use the resulting masks to generate geometry only for the set bits [S8, unofficial].

**Formulas:**
For the array-based approach, a face at position $P$ in direction $D$ is visible if:
$$ \text{Visible}(P, D) = \neg \text{Solid}(P + D) \land \text{InBounds}(P + D) $$
Where $\text{Solid}(V)$ returns true if voxel $V$ is opaque/solid, and $\text{InBounds}$ checks grid limits [S1, S11, unofficial].

For the bitmask approach (1D linearization of a 2D slice or 3D chunk with stride $W$):
$$ \text{Visible}_{\text{Left}} = M \ \& \ \sim(M \gg 1) $$
$$ \text{Visible}_{\text{Right}} = M \ \& \ \sim(M \ll 1) $$
Where $M$ is the voxel bitmask and $\gg, \ll$ are bitwise shifts [S8, unofficial].

**Parameters:**
*   **Voxel Type:** Typically a byte or enum. Common values: 0 (Air), 1+ (Solid/Opaque) [S1, S4, unofficial].
*   **Chunk Size:** Common sizes are $16 \times 16 \times 16$ or $16 \times 256 \times 16$ [S5, S11, unofficial].
*   **Transparency Handling:** If a neighbor is transparent, the face may still be generated depending on the rendering pass (see [Two-pass transparent meshing with opaque separation](4831-two-pass-transparent-meshing-with-opaque-separation.md)) [S11, unofficial].

**Edge Cases and Pitfalls:**
*   **Chunk Boundaries:** Adjacent chunks must be checked. If a voxel at $x=0$ has a neighbor at $x=-1$ (in the previous chunk), failing to check this results in rendering the chunk's outline, killing performance [S5, unofficial].
*   **Bottom Face Culling:** Some implementations explicitly cull all bottom faces (`renderFlag = false`) regardless of neighbors, assuming terrain is viewed from above or supported by the ground [S9, unofficial].
*   **Side Face Occlusion:** In some specific implementations, side faces are also culled if a neighbor exists *above* the neighbor position (checking for overhangs), though this is less common in standard voxel engines [S9, unofficial].
*   **Mutual Occlusion in Set-Based Extraction:** When using set-based extraction (e.g., Sobierajski's method), the order of iteration or set removal logic must handle mutual occlusion correctly to ensure only one face is kept between two adjacent voxels [S10, unofficial].

**Pseudocode (Array-Based):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_mesh(voxels: Array3D, chunk_width: int, chunk_height: int, chunk_depth: int) -> List[Quad]:
    """
    Generates visible faces for a voxel chunk using array-based neighbor checks.
    """
    visible_faces = []
    # Directions: Up, Down, Left, Right, Front, Back
    # Vectors: (0,1,0), (0,-1,0), (-1,0,0), (1,0,0), (0,0,-1), (0,0,1)
    directions = [
        (0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0), (0, 0, -1), (0, 0, 1)
    ]
    # Corresponding normals for geometry generation
    normals = [
        (0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0), (0, 0, -1), (0, 0, 1)
    ]

    for x in range(chunk_width):
        for y in range(chunk_height):
            for z in range(chunk_depth):
                # Skip empty voxels
                if not voxels.is_solid(x, y, z):
                    continue

                for i in range(6):
                    dx, dy, dz = directions[i]
                    nx, ny, nz = x + dx, y + dy, z + dz

                    # Check bounds
                    if not (0 <= nx < chunk_width and 
                            0 <= ny < chunk_height and 
                            0 <= nz < chunk_depth):
                        # Out of bounds is considered "air" -> Face is visible
                        visible_faces.append(create_quad(x, y, z, normals[i]))
                        continue

                    # Check neighbor solidity
                    if not voxels.is_solid(nx, ny, nz):
                        # Neighbor is air/transparent -> Face is visible
                        visible_faces.append(create_quad(x, y, z, normals[i]))

    return visible_faces

def create_quad(x, y, z, normal):
    """
    Creates a quad geometry for a voxel face.
    Assumes voxel size is 1.0.
    """
    # Base position
    px, py, pz = float(x), float(y), float(z)
    length = 1.0
    
    # Define vertices based on normal to form a quad
    # This is a simplified representation; actual implementation depends on coordinate system
    if normal == (0, 1, 0): # Top
        return Quad([(px, py+length, pz), (px+length, py+length, pz), 
                     (px+length, py+length, pz+length), (px, py+length, pz+length)])
    elif normal == (0, -1, 0): # Bottom
        return Quad([(px, py, pz+length), (px+length, py, pz+length), 
                     (px+length, py, pz), (px, py, pz)])
    elif normal == (-1, 0, 0): # Left
        return Quad([(px, py, pz), (px, py+length, pz), 
                     (px, py+length, pz+length), (px, py, pz+length)])
    elif normal == (1, 0, 0): # Right
        return Quad([(px+length, py, pz+length), (px+length, py+length, pz+length), 
                     (px+length, py+length, pz), (px+length, py, pz)])
    elif normal == (0, 0, -1): # Front
        return Quad([(px, py, pz), (px+length, py, pz), 
                     (px+length, py+length, pz), (px, py+length, pz)])
    elif normal == (0, 0, 1): # Back
        return Quad([(px+length, py, pz+length), (px, py, pz+length), 
                     (px, py+length, pz+length), (px+length, py+length, pz+length)])
```

## Subtopics

### [Voxel Block Shape & Culling Configuration](2176-voxel-block-shape-culling-configuration.md)
Voxel Block Shape & Culling Configuration is a trait-based configuration system for voxel mesh generation that defines block geometry, transparency culling, and lighting per block type. It solves the problem of rigid, single-shape meshing by allowing each block type to specify its own shape (e.g., cube, ramp, fluid) and culling behavior (e.g., opaque, transparent merged, transparent unmerged). It sets itself apart from [Face Culling](13637-face-culling.md) by providing the *rules* for when and how faces are culled and shaped, rather than the geometric algorithm that removes adjacent faces [G]. It differs from [Voxel Block Placement with Face Culling](923-voxel-block-placement-with-face-culling.md) by decoupling the block's logical identity and rendering properties from its physical placement logic [G].

### [Two-pass transparent meshing with opaque separation](4831-two-pass-transparent-meshing-with-opaque-separation.md)
A meshing strategy that separates opaque and transparent geometry into two distinct passes to ensure correct rendering order and reduce overdraw. It solves the problem of rendering non-opaque blocks by generating opaque faces between air/transparent blocks and transparent faces only for blocks touching air. This method sets itself apart from single-pass voxel meshing by explicitly decoupling the geometry generation for opaque and transparent materials, allowing the renderer to draw the opaque world first and then the semi-transparent world on top without clearing the frame buffer.

### [Block Visibility Culling](5334-block-visibility-culling.md)
Block Visibility Culling determines which voxel blocks or surface patches need to be rendered based on camera position and orientation, avoiding unnecessary mesh updates when the camera has not moved significantly or changed its primary viewing direction. It solves the problem of rendering invisible surfaces by evaluating the geometric relationship between face normals and the view direction. Unlike [Voxel Block Placement with Face Culling](923-voxel-block-placement-with-face-culling.md) which relies on adjacency to empty space, this method explicitly checks visibility relative to the camera.

### [Extraction of Surface Points (Sobierajski)](5721-extraction-of-surface-points-sobierajski.md)
Extraction of Surface Points is a fast display method for the direct rendering of boundary surfaces by extracting only visible boundary voxels from volume data. It operates directly on individual voxel boundaries using orthographic visibility tests and 2D boundary tracing to determine which voxels to render.

### [Opacity-based Mesh Culling](8759-opacity-based-mesh-culling.md)
Opacity-based Mesh Culling reduces polygon mesh complexity by discarding faces whose intersection points all fall below a low opacity threshold, retaining only visually significant geometry. It differs from its sibling [Voxel Face Culling](8747-voxel-face-culling.md), which removes faces based on voxel adjacency during generation, by operating on the final extracted polygonal mesh using accumulated opacity values.

### [From-Region Visibility Preprocessing](9048-from-region-visibility-preprocessing.md)
From-region visibility preprocessing is a technique that precomputes which geometric primitives are visible from specific regions of the viewing space, allowing the renderer to discard occluded geometry during traversal.

### [Blocky Terrain Meshing with Precomputed Culling](12784-blocky-terrain-meshing-with-precomputed-culling.md)
Blocky Terrain Meshing with Precomputed Culling is a surface extraction method for blocky terrains that optimizes mesh generation by using precomputed bitmasks to determine face occlusion, avoiding full Constructive Solid Geometry (CSG) computations at runtime. It differs from its parent [Voxel Face Culling](8747-voxel-face-culling.md) by extending simple neighbor checks to complex model-side occlusion via a baked culling matrix, and from sibling methods by relying on rasterization-based shape comparison during library baking rather than runtime geometric intersection tests.

### [Projection-based Culling](16407-projection-based-culling.md)
Projection-based culling is a family of optimization techniques that determine the visibility of geometric primitives by transforming their vertices into camera or projection space and testing them against depth buffers, masks, or orientation vectors [G]. It solves the problem of rendering or processing large sets of geometry (voxels or meshes) by discarding primitives that are occluded, back-facing, or outside the viewing frustum, thereby reducing the workload for the rasterizer or subsequent processing stages [G]. This family is distinguished from spatial partitioning methods (like [Block Visibility Culling](5334-block-visibility-culling.md)) by relying on explicit per-vertex projection tests rather than hierarchical spatial queries, and from simple face culling ([Face Culling](13637-face-culling.md)) by incorporating view-dependent visibility checks [G].

### Smart Leaf Rendering
A leaf block rendering strategy that preserves alpha cutouts on outer leaf surfaces while culling internal faces to reduce vertex count [S14, unofficial]. It uses a global static enum `sLeafRenderMode` (defaulting to `ChunkRenderer::LeafRenderMode::Smart`) to control leaf culling behavior [S14, unofficial].

### Hidden Face Extension
A proposed optimization where the 2D grid includes a 'don't care' state (2) to allow rectangles to extend into hidden areas, potentially reducing total rectangle count [S7, unofficial]. While this might reduce mesh size, it increases the load on the rasterizer [S7, unofficial].

### Immediate Mode Optimization (Single Draw Call)
Uses a single `glBegin/glEnd` block for the entire frame or chunk, rather than one per block, to reduce driver overhead [S1, unofficial]. It implements six separate methods (one for each face direction) that return a boolean indicating if the face should be rendered based on the neighbor block type, using conditional `if` statements in the draw method [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(N)$ where $N$ is the number of voxels in the chunk, as each voxel is visited once and checked against 6 neighbors [S1, S8, unofficial]. Bitmask approaches reduce the constant factor significantly by processing bits in parallel [S8, unofficial].
*   **Memory:** $O(F)$ where $F$ is the number of visible faces. In dense terrain, $F \ll 6N$, leading to significant memory savings compared to naive rendering [S5, unofficial].

**Measured Performance:**
*   For a 5x5x5 solid cube, Voxel Face Culling reduces the quad count from 750 (all faces) to 150 (exposed faces) [S1, unofficial].
*   For a 226,036 voxel model, it reduces the triangle count to 138,260 (5% of the naive approach) [S7, unofficial].
*   In a 16x256x16 chunk, it reduces rendered triangles from 786,432 to 33,792 [S11, unofficial].
*   With this optimization, performance allows running more than 14,440 chunks on an Intel Core i7 2.5 GHz / AMD Radeon HD 6770M system, whereas without it, only ~20 chunks were drawable [S5, unofficial].
*   4096 cubes rendered at ~60 FPS on the author's system [S9, unofficial].

**Scaling:**
*   The optimization scales well with chunk size because the ratio of internal to external faces decreases as the volume increases, but the absolute number of generated triangles remains proportional to the surface area [S5, unofficial].
*   Bitmask culling scales better than array-based culling for large homogeneous regions due to cache locality and bitwise parallelism [S8, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Drastic reduction in triangle count and draw calls; simple to implement; effective for homogeneous terrain [S5, S9, unofficial].
*   **Limitations:** Does not handle transparency correctly without additional passes (e.g., [Two-pass transparent meshing with opaque separation](4831-two-pass-transparent-meshing-with-opaque-separation.md)); chunk boundary checks are critical and error-prone [S5, unofficial]; bottom faces may need explicit culling logic [S9, unofficial].

**When to Use:**
*   Use for blocky, voxel-based terrains where most voxels are solid and opaque [S5, unofficial].
*   Use when GPU fill-rate is the bottleneck [S5, unofficial].

**When Not to Use:**
*   Do not use for highly transparent or volumetric scenes without modification [S11, unofficial].
*   Do not use if the scene is sparse (e.g., scattered objects), as the overhead of neighbor checks may outweigh the benefits [G].

## Background
Voxel Face Culling originated as a fundamental optimization in early voxel engines and games like Minecraft to make real-time rendering of large voxel worlds feasible [S1, S5, unofficial]. It was widely discussed in early 2010s game development forums and Stack Overflow threads as a necessary step beyond brute-force voxel rendering [S1, S5, unofficial]. The bitmask-based variant was popularized in later devlogs (e.g., YNL - Vozel) as a performance enhancement over naive neighbor checking [S8, unofficial]. It is used in virtually all modern voxel engines, often in conjunction with greedy meshing and chunk-based rendering [S2, S5, unofficial].

## Sources
[S1] How to stop rendering invisible faces, https://stackoverflow.com/questions/10045454/how-to-stop-rendering-invisible-faces, fetched 2026-10-26 (unofficial)
[S2] Phase 2: voxel engine com chunks, meshing e edição, https://github.com/EduardoLavall/blockbound/issues/4, fetched 2026-10-26 (unofficial)
[S3] mohamedmansour/image-to-voxel, https://github.com/mohamedmansour/image-to-voxel, fetched 2026-10-26 (unofficial)
[S4] aaasen/voxel-party, https://github.com/aaasen/voxel-party, fetched 2026-10-27 (unofficial)
[S5] Optimising Voxel World Rendering, https://gamedev.stackexchange.com/questions/117398/optimising-voxel-world-rendering, fetched 2026-10-27 (unofficial)
[S6] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
[S7] Voxel Rendering Techniques - Medium, https://medium.com/@fogleman/voxel-rendering-techniques-fa8d869457ca, fetched 2026-10-27 (unofficial)
[S8] Devlog #1.3: Hidden-face Culling - YNL, https://yunasawa.itch.io/ynl-vozel/devlog/1028290/devlog-13-hidden-face-culling, fetched 2026-10-27 (unofficial)
[S9] cadenmbond/Voxel-Terrain-Generation, https://github.com/cadenmbond/Voxel-Terrain-Generation, fetched 2026-10-27 (unofficial)
[S10] Hunternif/VoxelArchitecture, https://github.com/Hunternif/VoxelArchitecture, fetched 2026-10-27 (unofficial)
[S11] How I've optimized chunk generation in my Minecraft clone, https://dev.to/mainr/how-ive-optimized-chunk-generation-in-my-minecraft-clone-i78, fetched 2026-10-28 (unofficial)
[S12] Voxel-Based Procedural Terrain Generation | PDF | Voxel | Rendering ..., https://www.scribd.com/document/840779393/Procedural-Terrain-Generation-Using-Voxels, fetched 2026-10-29 (unofficial)
[S13] Voxel engine to draw cubes, https://codereview.stackexchange.com/questions/184258, fetched 2026-10-30 (unofficial)
[S14] ldominiq/ft_minecraft, https://github.com/ldominiq/ft_minecraft, fetched 2026-10-27 (unofficial)
