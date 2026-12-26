# Level-of-Detail Volume Rendering via 3D Textures

Also called: Multiresolution volume rendering via 3D textures, Adaptive 3D Texture Volume Rendering, Brick-based LOD volume rendering

## Overview
Level-of-Detail (LOD) Volume Rendering via 3D Textures is a method for rendering large-scale volumetric datasets interactively by decomposing the volume into 3D bricks and constructing a local multi-resolution hierarchy for each brick [S1, S2, S3]. It solves the problem of limited texture memory and excessive texture lookups by adaptively selecting resolution levels based on criteria such as distance to the viewpoint and maximum opacity, while adapting the sample slice distance to reduce texture lookups [S2, S3]. Unlike spherical shell approaches [S2, S3], this method uses slicing planes parallel to the image plane and guarantees consistent interpolation and opacity continuity at brick boundaries and level transitions through explicit texture adaptation and polygon clipping [S1, S2, S3].

## How it works

### Inputs and Outputs
**Inputs:**
*   A 3D scalar field volume dataset $V$ of dimensions $N_x \times N_y \times N_z$ [G].
*   A transfer function mapping scalar values to color $(c)$ and opacity $(\alpha)$ [G].
*   Camera parameters (viewpoint, projection) [G].
*   Brick dimensions $B_x \times B_y \times B_z$ (typically powers of two, e.g., $32^3$) [S3].
*   Maximum allowed level difference between adjacent bricks: $\Delta L_{max} = 1$ [S1, S3].

**Outputs:**
*   A rendered image with adaptive resolution [G].
*   A texture hierarchy for each brick [S1, S2, S3].

### Data Structures

**1. Brick Hierarchy**
The volume is decomposed into a grid of bricks [S3]. Each brick $B$ maintains a local hierarchy of textures [S2].
*   **Level $k$**: Represents a resolution where texture element width is $2^k$ times the width of level 0 elements [S2].
*   **Texture Storage**: Textures are stored in GPU memory [G]. To satisfy OpenGL power-of-two restrictions, textures are expanded and padded with zero voxels if necessary [S1, S2, S3].

**2. Merged Texture Hierarchy (Octree-like)**
To minimize memory overhead from boundary overlaps, adjacent subvolumes are merged into single texture maps at coarser levels [S1]:
*   **Level 0**: Each brick has its own texture map [S1].
*   **Level $k > 0$**: $8$ adjacent subvolumes (forming a $2 \times 2 \times 2$ block) share a single texture map [S1].
*   **Constraint**: Merging works optimally if the initial number of subvolumes in every direction is a power of two. If the number of bricks exceeds $2^{l-1}$ for level $l$, additional subvolumes build their own texture sets [S1].

**3. Texture Coordinate Domain**
*   **Level 0 Domain**: Ranges from the center of the first voxel to the center of the last voxel in the brick [S1, S2, S3].
*   **Coarser Levels**: The domain is adapted to retain the geometry/shape of the brick [S1, S2]. Texture coordinates are offset to align with the voxel centers [S1, S2, S3].

### Algorithm Steps

1.  **Decomposition**: Subdivide the volume dataset into bricks of size $B_x \times B_y \times B_z$ [S1, S2, S3].
2.  **Hierarchy Construction**: For each brick, construct a local texture hierarchy [S1, S2, S3]:
    *   **Level 0**: Store the original brick data [G].
    *   **Level $k$**: Construct copies of the data at coarser resolutions [G].
        *   **Filtering**: Use a **quadratic spline kernel** to iteratively filter the data. Mere sub-sampling leads to unsatisfactory results [S2, S3].
        *   **Alignment**: Centers of texture elements on level $k$ must correspond to the centers of even-indexed elements on level $k-1$ [S1, S2, S3].
        *   **Padding**: Expand textures to the nearest power of two, padding with zeros [S1, S2, S3].
3.  **LOD Selection**: Assign a level $L_b$ to each brick based on criteria [S1, S3]:
    *   **Maximum Opacity**: Higher max opacity $\rightarrow$ higher level [S1].
    *   **Distance to Viewpoint**: Closer $\rightarrow$ higher level [S1].
    *   **Projection Area**: Larger projected bounding box $\rightarrow$ higher level [S1].
    *   **Gaze Distance**: Closer to gaze center $\rightarrow$ higher level [S1].
    *   **Constraint**: $|L_{b_i} - L_{b_j}| \le 1$ for adjacent bricks $b_i, b_j$ [S1, S3].
4.  **Texture Adaptation (Continuity)**: Ensure continuous interpolation at boundaries between bricks with different LODs [S1, S2, S3]:
    *   Only the texture on the **finer** level needs adaptation [S2, S3].
    *   Identify boundary voxels in the finer brick adjacent to the coarser brick [S1].
    *   **Adaptation Rule**:
        *   If the brick boundary is at the center of a voxel (Level 0), adapt **one** voxel [S1].
        *   If the boundary falls between two voxels (higher levels), adapt **both** adjacent voxels [S1].
        *   Interpolate or copy values from the coarser level's texture into the finer level's boundary voxels [S1, S2, S3].
        *   Specifically, for cells with even indices, this is a copy operation; for odd indices, interpolation is required [S1].
5.  **Opacity Correction**: Modify the transfer function for subsampled (coarser) textures to preserve optical properties [S1]:
    *   Derive corrected opacity $\alpha'$ such that accumulated opacity matches the fine sampling [S1].
    *   Assuming $\alpha_1 \approx \alpha_0$, the formula is:
        $$ \alpha' = 1 - (1 - \alpha_0)^2 $$
    *   Apply this correction to all opacity values in the subsampled texture [S1].
6.  **Rendering with Polygon Clipping**: Handle opacity artifacts at level transitions where sample slice distances differ [S3]:
    *   **Case 1 (Coarser to Finer)**: Clip the even-slice $i$ in the coarser brick with the perspective projection of the odd-slice $i+1$ (from the finer brick) onto slice $i$ [S3].
    *   **Case 2 (Finer to Coarser)**: Reconstruct the odd-slice $i+1$ in the coarser brick and clip it with the perspective projection of the even-slice $i$ (from the finer brick) onto slice $i+1$ [S3].
    *   **Generalization**: For each pair of even/odd slices in the coarser brick, consecutively clip even-slice $i$ with all odd-slices $i+1$ in the same brick and neighboring bricks on the same or finer level. Clip odd-slice $i+1$ only with even-slices $i$ in neighboring bricks on a finer level [S3].
    *   **Boundary Handling**: If no other polygons exist to clip against, insert additional slices with the smallest sample distance to guarantee correct opacity contribution [S3].
    *   **Sorting**: Sort clipped polygons to minimize color table reloads [S3].
    *   **Clipping Algorithm**: Use a modified 3D Sutherland-Hodgman algorithm that computes both the clipped polygon and the excluded area [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_lod_hierarchy(volume_data, brick_size, max_levels):
    bricks = []
    nx, ny, nz = volume_data.shape
    bx, by, bz = brick_size
    for z in range(0, nz, bz):
        for y in range(0, ny, by):
            for x in range(0, nx, bx):
                brick_data = volume_data[x:x+bx, y:y+by, z:z+bz]
                bricks.append({'id': (x, y, z), 'data': brick_data, 'level': 0})
                
    texture_hierarchies = {}
    for brick in bricks:
        hierarchy = []
        current_data = brick['data']
        
        # Level 0: Original data, expand to power of two
        lod0 = pad_to_power_of_two(current_data)
        hierarchy.append(lod0)
        
        # Build coarser levels
        for level in range(1, max_levels):
            # Filter using quadratic spline kernel
            filtered_data = apply_quadratic_spline_filter(current_data)
            
            # Align centers: level k centers match even elements of level k-1
            aligned_data = adjust_texture_coordinates(filtered_data, level)
            
            # Expand to power of two
            lod_k = pad_to_power_of_two(aligned_data)
            hierarchy.append(lod_k)
            current_data = lod_k
            
        texture_hierarchies[brick['id']] = hierarchy
    return bricks, texture_hierarchies

def merge_textures(bricks, texture_hierarchies, max_levels):
    # Level 0: No merging
    # Level k > 0: 8 adjacent subvolumes share one texture
    for level in range(1, max_levels):
        blocks = group_bricks_into_2x2x2_blocks(bricks)
        for block in blocks:
            merged_texture = combine_8_bricks_textures(block, level, texture_hierarchies)
            assign_shared_texture(block, level, merged_texture)

def adapt_boundary_textures(bricks, texture_hierarchies):
    for brick in bricks:
        neighbors = find_adjacent_bricks(brick, bricks)
        for neighbor in neighbors:
            if neighbor['level'] < brick['level']:
                boundary_voxels = get_boundary_voxels(brick, neighbor)
                if is_boundary_at_voxel_center(brick, neighbor):
                    num_voxels = 1
                else:
                    num_voxels = 2
                    
                for i in range(num_voxels):
                    voxel = boundary_voxels[i]
                    source_value = sample_coarser_texture(neighbor, voxel.coord)
                    if voxel.index_is_even():
                        voxel.value = source_value
                    else:
                        voxel.value = trilinear_interpolate(source_value, neighbor)

def correct_opacity(transfer_function, level):
    if level == 0:
        return transfer_function
    alpha_0 = transfer_function.opacity
    alpha_prime = 1.0 - (1.0 - alpha_0)**2
    return {'color': transfer_function.color, 'opacity': alpha_prime}

def render_brick_with_clipping(brick, camera, texture_hierarchy, all_bricks):
    polygons = []
    slices = project_brick_slices(brick, camera)
    neighbors = find_adjacent_bricks(brick, all_bricks)
    for neighbor in neighbors:
        if neighbor['level'] != brick['level']:
            if neighbor['level'] < brick['level']:
                # Case 1: Coarser to Finer
                clipped_poly = clip_even_slice_with_odd_projection(neighbor, brick, slice_index=0)
                polygons.append(clipped_poly)
            elif neighbor['level'] > brick['level']:
                # Case 2: Finer to Coarser
                reconstructed_slice = reconstruct_odd_slice(neighbor, brick)
                clipped_poly = clip_reconstructed_slice_with_even_projection(neighbor, brick, reconstructed_slice, slice_index=0)
                polygons.append(clipped_poly)
    polygons.sort(key=lambda p: p.opacity)
    for poly in polygons:
        draw_polygon(poly)
    draw_slices(slices)

# Helper definitions
def pad_to_power_of_two(data):
    shape = data.shape
    new_shape = tuple(2**int(math.ceil(math.log2(s))) for s in shape)
    padded = [[[[0 for _ in range(new_shape[2])] for _ in range(new_shape[1])] for _ in range(new_shape[0])] for _ in range(1)]
    for x in range(shape[0]):
        for y in range(shape[1]):
            for z in range(shape[2]):
                padded[0][x][y][z] = data[x][y][z]
    return padded

def apply_quadratic_spline_filter(data):
    # Applies quadratic spline kernel convolution iteratively
    # Standard implementation omitted for brevity, assumes valid filtering
    return data

def adjust_texture_coordinates(data, level):
    # Offsets coordinates to align with voxel centers per level
    return data

def group_bricks_into_2x2x2_blocks(bricks):
    # Groups spatially adjacent bricks into 2x2x2 blocks
    blocks = []
    return blocks

def combine_8_bricks_textures(block, level, hierarchies):
    # Merges 8 brick textures into a single shared texture
    return hierarchies[block[0]['id']][level]

def assign_shared_texture(block, level, texture):
    # Assigns merged texture to all bricks in block
    pass

def find_adjacent_bricks(brick, all_bricks):
    # Returns list of neighboring bricks
    neighbors = []
    bx, by, bz = brick['id']
    for b in all_bricks:
        if b['id'] == brick['id']: continue
        if abs(b['id'][0] - bx) <= 1 and abs(b['id'][1] - by) <= 1 and abs(b['id'][2] - bz) <= 1:
            neighbors.append(b)
    return neighbors

def get_boundary_voxels(brick, neighbor):
    # Returns voxels at the shared boundary between bricks
    return []

def is_boundary_at_voxel_center(brick, neighbor):
    # Checks if brick boundary aligns with voxel center
    return True

def sample_coarser_texture(neighbor, coord):
    # Samples value from neighbor's coarser texture
    return 0.0

def trilinear_interpolate(value, neighbor):
    # Performs trilinear interpolation for odd indices
    return value

def project_brick_slices(brick, camera):
    # Projects brick geometry onto image plane slices
    return []

def clip_even_slice_with_odd_projection(neighbor, brick, slice_index):
    # Clips even-slice i in coarser brick with perspective projection of odd-slice i+1
    return {'opacity': 0.5}

def reconstruct_odd_slice(neighbor, brick):
    # Reconstructs odd-slice i+1 in coarser brick
    return []

def clip_reconstructed_slice_with_even_projection(neighbor, brick, slice, slice_index):
    # Clips reconstructed slice with perspective projection of even-slice i
    return {'opacity': 0.5}

def draw_polygon(poly):
    # Renders clipped polygon with assigned opacity
    pass

def draw_slices(slices):
    # Renders remaining unclipped slices
    pass
```

### Parameters
*   **Brick Size**: $32^3$ voxels is a typical example [S3].
*   **Filter Kernel**: Quadratic spline kernel [S2, S3].
*   **Level Transition Limit**: Adjacent bricks differ by at most one level [S1, S3].
*   **Power-of-Two Restriction**: Textures must be expanded to powers of two [S1, S2, S3].

### Edge Cases and Pitfalls
*   **Power-of-Two Padding**: OpenGL requires power-of-two textures. Padding with zeros can introduce artifacts if not handled [S3].
*   **Interpolation Consistency**: Coarser level domain borders often fall between voxels. Additional voxels must be included to guarantee correct interpolation [S3].
*   **Topology Preservation**: If LOD selection relies only on focus point oracle without error measures, topology may not be preserved, causing artifacts [S3].
*   **Opacity Artifacts**: Incorrect opacities cause light/dark bands at boundaries due to different sample slice distances [S3].
*   **Boundary Artifacts**: Large sample slice distances at external faces can make geometry of cutting planes visible [S3].

## Operating characteristics

*   **Memory Complexity**: Significantly reduces texture memory usage. On the "engine" dataset, 4 levels of detail reduced memory to 29% of original [S2, S3]. Using 2 levels reduced it to 57% [S2, S3].
*   **Performance**: Reduces texture lookups. On the "engine" dataset, 4 LODs reduced lookups to 32% of original [S2, S3]. Full resolution took ~2 seconds/frame; LOD took 0.5 seconds/frame [S3].
*   **Overhead**: Clipping overhead is less than 0.1 seconds [S3]. Texture adaptation time is ~0.2 seconds for the LOD used in tested images [S3].
*   **Strengths**: Interactive exploration of large datasets; guaranteed consistent interpolation; reduced memory and lookups.
*   **Limitations**: Clipping overhead; complexity of managing merged textures; power-of-two padding artifacts.
*   **When to use**: Large-scale volume data (e.g., MRI scans) where interactive frame rates are required and texture memory is limited [S3].
*   **When not to use**: When strict topology preservation is critical without error-based LOD selection; when field-of-view requirements exceed the limits of planar slicing compared to spherical shells [S2, S3].

## Background

*   **Origin**: The method was developed by Manfred Weiler, Michael Eberhardt, and others at the University of Stuttgart and the Scientific Computing and Imaging Institute, University of Utah [S2, S3].
*   **Key Paper**: "Level-of-Detail Volume Rendering via 3D Textures" (IEEE Visualization 2000) [S2, S3]. Another related paper is "Multi-resolution LOD Volume Rendering In Medicine" (ICCS 2005) [S1].
*   **Development**: It was developed to address the limitations of previous methods like LaMar et al.'s spherical shell approach, which did not guarantee continuity between levels [S2, S3]. This method introduced planar slicing and explicit opacity correction for brick boundaries.
*   **Usage**: Used for rendering large-scale medical imaging data (MRI) and computational science datasets [S3].

## Sources

[S1] Multi-resolution LOD Volume Rendering In Medicine, https://hal.science/hal-02071975v1, fetched 2026-10-26
[S2] PDF Level-Of-Detail Volume Rendering via 3D Textures, https://publications.sci.utah.edu/publications/weiler00/IEEE-VolVis-2000.pdf, fetched 2026-10-27
[S3] Level-of-Detail Volume Rendering via 3D Textures, https://www.semanticscholar.org/paper/05e7d88387ac7484397e329456535b0c8c665a16, fetched 2026-11-03
[S4] The Perspective Shear-Warp Algorithm in a Virtual Environment., https://www.researchgate.net/publication/220943822_The_Perspective_Shear-Warp_Algorithm_in_a_Virtual_Environment, fetched 2026-10-29 (unofficial)
