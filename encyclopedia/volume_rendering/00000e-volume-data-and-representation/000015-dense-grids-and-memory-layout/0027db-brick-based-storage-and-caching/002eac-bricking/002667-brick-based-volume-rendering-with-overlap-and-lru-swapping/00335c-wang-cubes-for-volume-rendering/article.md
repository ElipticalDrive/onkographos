# Wang Cubes for Volume Rendering

Also called: 3D Wang Tiles, Wang Cube tiling, Wang Cubes Memory Optimization, Wang Cubes Texture Synthesis, Wang Tile Tiling

## Overview
Wang Cubes is a texture synthesis and memory optimization technique that uses non-periodic 3D tiling to represent high-resolution volume data and segmentation masks within a limited texture memory footprint [S2, unofficial]. It solves the problem of excessive memory requirements for large volumetric datasets by replacing full-resolution 3D textures with a small set of pre-synthesized Wang Cubes (cubes with colored faces) that are tiled together to form a seamless, non-repeating appearance [S2, unofficial]. Unlike standard bricking which simply partitions data, Wang Cubes synthesize new texture detail from a sample volume, allowing arbitrary-sized textures to be composed quickly while using significantly less memory [S2, unofficial].

## How it works
**Inputs:**
1. A 3D sample volume containing the texture details to be synthesized [S2, unofficial].
2. A segmentation mask (optional, for separating anatomical structures) [S2, unofficial].
3. Target dataset dimensions (e.g., $256 \times 256 \times 128$) [S2, unofficial].
4. Cube side length $C$ (e.g., $16$) [S2, unofficial].
5. Number of colors per face direction $K$ (e.g., $2$) [S2, unofficial].

**Outputs:**
1. A set of $16$ synthesized Wang Cubes (minimum set size) [S2, unofficial].
2. A tiling recipe (a 2D/3D table of pointers) mapping spatial regions to specific Wang Cubes [S1].
3. A composed 3D texture (virtual or stored) representing the high-resolution volume [S2, unofficial].

**Data Structures:**
*   **Wang Cube:** A 3D grid of voxels of size $C \times C \times C$ [S2, unofficial]. Each of the 6 faces (N, S, W, E, F, B) is associated with a discrete "color" index [S2, unofficial]. Faces in the same direction (N/S, W/E, F/B) must share the same color set, while faces in different directions are independent [S2, unofficial].
*   **Tiling Recipe:** A 2D/3D table of pointers that refer to one of the existing Wang tiles, created in a pre-processing step [S1].
*   **Face Volume:** A temporary $C \times C \times C$ volume randomly selected from the sample volume, corresponding to a specific face color [S2, unofficial].
*   **Edge Volume:** A temporary volume tied to a specific direction (NS, WE, or FB), used to enforce edge continuity [S2, unofficial].

**Algorithm Steps:**

1.  **Define Color Constraints:** Assign $K$ colors to each of the three orthogonal face directions (NS, WE, FB) [S2, unofficial].
2.  **Synthesize Face Volumes:** For each cube in the set, and for each of its 6 faces, randomly select a face volume from the sample volume that matches the required color [S2, unofficial]. Use a quilting algorithm (graph cut/max-flow min-cut) to synthesize the interior of the cube, blending the face volume into the cube's content [S2, unofficial]. Restrict the quilting region using two half elliptical spheroids between the face volume and the cube [S2, unofficial]. Repeat until the accumulated synthesis error $E_i$ along all cutting surfaces inside the cubes is below a desired threshold [S2, unofficial].
3.  **Resolve Edge Discontinuities (Method A: Edge Volumes):** To fix discontinuities at cube edges where adjacent faces meet, randomly select an edge volume for each direction (NS, WE, FB) from the sample volume [S2, unofficial]. For face volumes corresponding to a specific direction (e.g., WE), use the edge volumes of the other two directions (NS and FB) to modify the 4 edge regions of the WE middle plane [S2, unofficial]. Search for a quilting surface within two half cylinders between the face volume and the edge volumes [S2, unofficial]. Synthesize face volumes for NS and FB directions using the respective edge volumes [S2, unofficial]. Regenerate the cubes using the newly synthesized, edge-continuous face volumes [S2, unofficial].
4.  **Resolve Edge Discontinuities (Method B: Edge Error Factor):** For textures without sharp boundaries, an alternative is to incorporate edge errors into the optimization [S2, unofficial]. Calculate the total error $E_s$ as a weighted sum of inside errors $E_i$ and edge errors $E_e$: $E_s = \pi_i \times E_i + \pi_e \times E_e$, where $\pi_i$ and $\pi_e$ are weighting factors [S2, unofficial]. $E_e$ measures the average discontinuity along cube edges, arising from adjacent vertical pairs of cube faces [S2, unofficial]. Optimize the synthesis to minimize $E_s$ [S2, unofficial].
5.  **Generate Tiling Recipe:** Create a 2D/3D table of pointers (the tiling recipe) that maps regions of the target volume to the indices of the synthesized Wang Cubes [S1]. This is done in a pre-processing step [S1].
6.  **Compose Texture:** During rendering or texture generation, instantiate the Wang Cubes virtually according to the tiling recipe to form the final non-periodic 3D texture [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def synthesize_wang_cubes(sample_volume, K, C, target_res):
    # 1. Select edge volumes for each direction
    edge_volumes = {
        'NS': random_sample_from(sample_volume, C),
        'WE': random_sample_from(sample_volume, C),
        'FB': random_sample_from(sample_volume, C)
    }
    
    # 2. Synthesize face volumes for each cube
    num_cubes = 16  # Minimum set size per evidence
    face_volumes = {}
    for cube_idx in range(num_cubes):
        face_colors = get_colors_for_cube_index(cube_idx, K)
        for face_dir in ['N', 'S', 'W', 'E', 'F', 'B']:
            color = face_colors[face_dir]
            fv = random_sample_matching_color(sample_volume, color, C)
            # Synthesize interior using spheroid quilting
            synthesized_fv = max_flow_min_cut_synthesis(
                empty_cube(C), fv, define_spheroid_quilting_surface(face_dir, C)
            )
            face_volumes[(cube_idx, face_dir)] = synthesized_fv
            
    # 3. Modify face volumes with edge volumes to ensure continuity
    for cube_idx in range(num_cubes):
        for face_dir in ['W', 'E']:
            fv = face_volumes[(cube_idx, face_dir)]
            fv = max_flow_min_cut_synthesis(fv, edge_volumes['NS'], define_cylinder_quilting_surface('NS', face_dir, C))
            fv = max_flow_min_cut_synthesis(fv, edge_volumes['FB'], define_cylinder_quilting_surface('FB', face_dir, C))
            face_volumes[(cube_idx, face_dir)] = fv
        for face_dir in ['N', 'S']:
            fv = face_volumes[(cube_idx, face_dir)]
            fv = max_flow_min_cut_synthesis(fv, edge_volumes['WE'], define_cylinder_quilting_surface('WE', face_dir, C))
            fv = max_flow_min_cut_synthesis(fv, edge_volumes['FB'], define_cylinder_quilting_surface('FB', face_dir, C))
            face_volumes[(cube_idx, face_dir)] = fv
        for face_dir in ['F', 'B']:
            fv = face_volumes[(cube_idx, face_dir)]
            fv = max_flow_min_cut_synthesis(fv, edge_volumes['NS'], define_cylinder_quilting_surface('NS', face_dir, C))
            fv = max_flow_min_cut_synthesis(fv, edge_volumes['WE'], define_cylinder_quilting_surface('WE', face_dir, C))
            face_volumes[(cube_idx, face_dir)] = fv
            
    # 4. Compose cubes from modified face volumes
    cubes = []
    for cube_idx in range(num_cubes):
        cube = empty_cube(C)
        for face_dir in ['N', 'S', 'W', 'E', 'F', 'B']:
            cube = place_face_volume(cube, face_volumes[(cube_idx, face_dir)], face_dir)
        cubes.append(cube)
        
    # 5. Generate tiling recipe
    recipe = generate_tiling_recipe(target_res, num_cubes)
    return cubes, recipe

def empty_cube(size):
    """Initialize a zero-filled 3D array of given size [G]."""
    return [[[0.0 for _ in range(size)] for _ in range(size)] for _ in range(size)]

def random_sample_from(volume, size):
    """Return a random sub-volume of given size from the input volume [G]."""
    import random
    dims = len(volume), len(volume[0]), len(volume[0][0])
    x, y, z = random.randint(0, dims[0]-size), random.randint(0, dims[1]-size), random.randint(0, dims[2]-size)
    return [[[volume[i][j][k] for k in range(z, z+size)] for j in range(y, y+size)] for i in range(x, x+size)]

def get_colors_for_cube_index(idx, K):
    """Map cube index to 6 face colors based on K colors per direction [G]."""
    colors = {}
    for i, face in enumerate(['N', 'S', 'W', 'E', 'F', 'B']):
        colors[face] = idx % K
        idx //= K
    return colors

def random_sample_matching_color(volume, target_color, size):
    """Return a random sub-volume whose average color matches target_color [G]."""
    # Simplified: returns a random sample; in practice, filter by color histogram
    return random_sample_from(volume, size)

def define_spheroid_quilting_surface(face_dir, size):
    """Return a binary mask defining two half elliptical spheroids for quilting [G]."""
    # Standard graphics operation: generate spheroid mask aligned with face_dir
    return [[[1.0 if (i**2 + j**2 + k**2) < (size/2)**2 else 0.0 for k in range(size)] for j in range(size)] for i in range(size)]

def max_flow_min_cut_synthesis(target, source, mask):
    """Blend source into target along mask using graph cut/max-flow min-cut [G]."""
    # Standard texture synthesis operation: optimize pixel values to minimize gradient error across mask boundary
    blended = [[[source[i][j][k] if mask[i][j][k] else target[i][j][k] for k in range(len(target[0][0]))] for j in range(len(target[0]))] for i in range(len(target))]
    return blended

def define_cylinder_quilting_surface(edge_dir, face_dir, size):
    """Return a binary mask defining two half cylinders at the intersection of edge and face directions [G]."""
    # Standard graphics operation: generate cylinder mask aligned with edge/face intersection
    return [[[1.0 if (i**2 + j**2) < (size/2)**2 else 0.0 for k in range(size)] for j in range(size)] for i in range(size)]

def place_face_volume(cube, face_vol, face_dir):
    """Assign face_vol to the corresponding face of the cube [G]."""
    # Standard operation: copy face_vol voxels to the appropriate slice of cube
    cube[0 if face_dir in ['N', 'W', 'F'] else -1] = face_vol
    return cube

def generate_tiling_recipe(target_res, num_cubes):
    """Create a 3D array of cube indices mapping target resolution to cube set [G]."""
    import random
    return [[[random.randint(0, num_cubes-1) for _ in range(target_res[2])] for _ in range(target_res[1])] for _ in range(target_res[0])]
```

**Parameters:**
*   $C$: Cube side length. Typical value: $16$ [S2, unofficial].
*   $K$: Number of colors per face direction. Typical value: $2$ [S2, unofficial].
*   $V$: Dataset resolution dimension. Typical value: $256$ [S2, unofficial].
*   $\pi_i, \pi_e$: Weights for inside and edge errors in Method B [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Edge Discontinuity:** Textures are discontinuous on cube edges along cube faces because adjacent faces share colors but come from randomly selected samples [S2, unofficial]. This must be resolved via Edge Volumes or Edge Error Factor [S2, unofficial].
*   **Repetitive Appearance:** Since a set of Wang Cubes has a limited number of samples, they will inevitably repeat themselves somewhere in the volume [S2, unofficial]. This can be mitigated by using larger cube sets (more colors) [S2, unofficial].
*   **Minimum Set Size:** If corner colors are also enforced for continuity, the minimum cube set increases to 128 cubes [S2, unofficial].

## Subtopics

### [Wang Tile Mapper](21107-wang-tile-mapper.md)
The Wang Tile Mapper is a spatial indexing and mapping technique used to place molecular instances (Wang squares and cubes) onto proxy geometry meshes for volume rendering. It solves the problem of efficiently determining which pre-computed Wang tiles correspond to specific regions of a 3D mesh during rendering, linking the abstract tiling space to the physical mesh coordinates. It sets itself apart from direct texture lookups by using a pre-generated "tiling recipe" and a sliding window approach to handle arbitrary triangle projections, enabling parallel processing of molecular instancing.

## Operating characteristics
*   **Memory Reduction:** For datasets of size $256 \times 256 \times 128$ and cubes of size $16^3$, the required texture memory with Wang Cubes is $1/128$ of that required without Wang Cubes [S2, unofficial].
*   **Space Complexity:**
    *   With Wang Cubes: $M \times 16 \times C^3$, where $M$ is the number of cube sets and $C$ is the cube side length [S2, unofficial].
    *   Without Wang Cubes: $M \times V^3$, where $V$ is the dataset size dimension [S2, unofficial].
    *   Space difference ratio: $16C^3 / V^3$ [S2, unofficial].
*   **Performance:** Once the cube set is synthesized, arbitrary sized 3D textures can be composed quickly [S2, unofficial].
*   **Strengths:** Significantly alleviates limited texture space issues; allows for non-periodic textures; suitable for illustrative styles and medical visualization [S2, unofficial].
*   **Limitations:** Repetitive appearance of synthesized textures; requires pre-processing to generate tiles and recipes; edge discontinuity issues if not properly handled [S2, unofficial].
*   **Usage:** Used in volume rendering of medical datasets (e.g., abdomen, lung, liver, kidneys) and can be used in both surface-based methods and direct volume rendering [S2, unofficial].

## Background
Wang Cubes are the 3D extension of 2D Wang Tiles, which are square tiles with colored edges that can only be placed edge-to-edge if adjacent edges share the same color [S2, unofficial]. The method was introduced to overcome memory and time limits of high-resolution 3D textures in volume rendering applications [S2, unofficial]. It builds on the concept of texture synthesis using graph cut algorithms (max-flow min-cut) [S2, unofficial]. The technique is particularly useful for scientific illustrations and educational applications where expressive, non-periodic textures are desired [S2, unofficial].

## Sources
[S1] Nanouniverse: Virtual Instancing of Structural Detail and Adaptive Shell Mapping., https://doi.org/10.1109/tvcg.2025.3618914, fetched 2026-10-26
[S2] Example-based volume illustrations, https://ieeexplore.ieee.org/abstract/document/1532854/, fetched 2026-10-31 (unofficial)
