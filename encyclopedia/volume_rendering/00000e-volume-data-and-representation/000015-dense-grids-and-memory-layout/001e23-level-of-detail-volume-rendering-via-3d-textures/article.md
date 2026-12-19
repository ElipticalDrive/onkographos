# Level-of-Detail Volume Rendering via 3D Textures

Also called: Multiresolution volume rendering via 3D textures, Adaptive 3D Texture Volume Rendering, Brick-based LOD volume rendering

## Overview
Level-of-Detail (LOD) Volume Rendering via 3D Textures is a method for rendering large-scale volumetric datasets interactively by decomposing the volume into 3D bricks and constructing a local multi-resolution hierarchy for each brick [S1, S2, S3]. It solves the problem of limited texture memory and excessive texture lookups by rendering regions of interest at high resolution and distant or low-opacity regions at progressively lower resolutions [S1, S2]. Unlike spherical shell approaches [S2, S3], this method uses slicing planes parallel to the image plane and guarantees consistent interpolation and opacity continuity at brick boundaries and level transitions through explicit texture adaptation and polygon clipping [S1, S2, S3].

## How it works

### Inputs and Outputs
**Inputs:**
*   A 3D scalar field volume dataset $V$ of dimensions $N_x \times N_y \times N_z$.
*   A transfer function mapping scalar values to color $(c)$ and opacity $(\alpha)$.
*   Camera parameters (viewpoint, projection).
*   Brick dimensions $B_x \times B_y \times B_z$ (typically powers of two, e.g., $32^3$) [S3].
*   Maximum allowed level difference between adjacent bricks: $\Delta L_{max} = 1$ [S1, S3].

**Outputs:**
*   A rendered image with adaptive resolution.
*   A texture hierarchy for each brick.

### Data Structures

**1. Brick Hierarchy**
The volume is decomposed into a grid of bricks. Each brick $B$ maintains a local hierarchy of textures.
*   **Level $k$**: Represents a resolution where texture element width is $2^k$ times the width of level 0 elements. The texture dimensions are reduced by a factor of $2^k$ in each axis compared to level 0 [S1, S2, S3].
*   **Texture Storage**: Textures are stored in GPU memory. To satisfy OpenGL power-of-two restrictions, textures are expanded and padded with zero voxels if necessary [S1, S2, S3].

**2. Merged Texture Hierarchy (Octree-like)**
To minimize memory overhead from boundary overlaps, adjacent subvolumes are merged into single texture maps at coarser levels [S1]:
*   **Level 0**: Each brick has its own texture map.
*   **Level $k > 0$**: $8$ adjacent subvolumes (forming a $2 \times 2 \times 2$ block) share a single texture map [S1].
*   **Constraint**: Merging works optimally if the initial number of subvolumes in every direction is a power of two. If the number of bricks exceeds $2^{l-1}$ for level $l$, additional subvolumes build their own texture sets. If fewer, the hierarchy depth is reduced [S1].

**3. Texture Coordinate Domain**
*   **Level 0 Domain**: Ranges from the center of the first voxel to the center of the last voxel in the brick [S1, S2, S3].
*   **Coarser Levels**: The domain is adapted to retain the geometry/shape of the brick. Texture coordinates are offset to align with the voxel centers [S1, S2, S3].

### Algorithm Steps

1.  **Decomposition**: Subdivide the volume dataset into bricks of size $B_x \times B_y \times B_z$ [S1, S2, S3].
2.  **Hierarchy Construction**: For each brick, construct a local texture hierarchy:
    *   **Level 0**: Store the original brick data.
    *   **Level $k$**: Construct copies of the data at coarser resolutions.
        *   **Filtering**: Use a **quadratic spline kernel** to iteratively filter the data. Mere sub-sampling leads to unsatisfactory results [S2, S3].
        *   **Alignment**: Centers of texture elements on level $k$ must correspond to the centers of even-indexed elements on level $k-1$ [S1, S2, S3].
        *   **Padding**: Expand textures to the nearest power of two, padding with zeros [S1, S2, S3].
3.  **LOD Selection**: Assign a level $L_b$ to each brick based on criteria [S1, S3]:
    *   **Maximum Opacity**: Higher max opacity $\rightarrow$ higher level.
    *   **Distance to Viewpoint**: Closer $\rightarrow$ higher level.
    *   **Projection Area**: Larger projected bounding box $\rightarrow$ higher level.
    *   **Gaze Distance**: Closer to gaze center $\rightarrow$ higher level.
    *   **Constraint**: $|L_{b_i} - L_{b_j}| \le 1$ for adjacent bricks $b_i, b_j$ [S1, S3].
4.  **Texture Adaptation (Continuity)**: Ensure continuous interpolation at boundaries between bricks with different LODs [S1, S2, S3]:
    *   Only the texture on the **finer** level needs adaptation [S2, S3].
    *   Identify boundary voxels in the finer brick adjacent to the coarser brick.
    *   **Adaptation Rule**:
        *   If the brick boundary is at the center of a voxel (Level 0), adapt **one** voxel [S1].
        *   If the boundary falls between two voxels (higher levels), adapt **both** adjacent voxels [S1].
        *   Interpolate or copy values from the coarser level's texture into the finer level's boundary voxels [S1, S2, S3].
        *   Specifically, for cells with even indices, this is a copy operation; for odd indices, interpolation is required [S1].
5.  **Opacity Correction**: Modify the transfer function for subsampled (coarser) textures to preserve optical properties [S1]:
    *   Derive corrected opacity $\alpha'$ such that accumulated opacity matches the fine sampling.
    *   Assuming $\alpha_1 \approx \alpha_0$, the formula is:
        $$ \alpha' = 1 - (1 - \alpha_0)^2 $$
    *   Apply this correction to all opacity values in the subsampled texture [S1].
6.  **Rendering with Polygon Clipping**: Handle opacity artifacts at level transitions where sample slice distances differ [S3]:
    *   **Case 1 (Coarser to Finer)**: Clip the even-slice $i$ in the coarser brick with the perspective projection of the odd-slice $i+1$ (from the finer brick) onto slice $i$. Render the clipped polygon in region $C$ with the same opacity as the finer level [S3].
    *   **Case 2 (Finer to Coarser)**: Reconstruct the odd-slice $i+1$ in the coarser brick and clip it with the perspective projection of the even-slice $i$ (from the finer brick) onto slice $i+1$. Render the clipped polygon in region $C$ with corrected opacity $\alpha_{k+1}$ [S3].
    *   **Generalization**: For each pair of even/odd slices in the coarser brick, consecutively clip even-slice $i$ with all odd-slices $i+1$ in the same brick and neighboring bricks on the same or finer level. Clip odd-slice $i+1$ only with even-slices $i$ in neighboring bricks on a finer level [S3].
    *   **Boundary Handling**: If no other polygons exist to clip against, insert additional slices with the smallest sample distance to guarantee correct opacity contribution [S3].
    *   **Sorting**: Sort clipped polygons to minimize color table reloads [S3].
    *   **Clipping Algorithm**: Use a modified 3D Sutherland-Hodgman algorithm that computes both the clipped polygon and the excluded area [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_lod_hierarchy(volume_data, brick_size, max_levels):
    """
    Decomposes volume into bricks and builds local texture hierarchies.
    """
    bricks = decompose_volume(volume_data, brick_size)
    texture_hierarchies = {}
    
    for brick in bricks:
        brick_id = brick.id
        brick_data = brick.get_data()
        hierarchy = []
        
        # Level 0: Original data
        # Expand to power of two if necessary
        lod0 = expand_to_power_of_two(brick_data)
        hierarchy.append(lod0)
        
        # Build coarser levels
        current_data = lod0
        for level in range(1, max_levels):
            # Filter using quadratic spline kernel
            # Sub-sampling alone is insufficient
            filtered_data = filter_quadratic_spline(current_data)
            
            # Align centers: level k centers match even elements of level k-1
            # Adapt domain coordinates for texture sampling
            aligned_data = align_texture_domain(filtered_data, level)
            
            # Expand to power of two
            lod_k = expand_to_power_of_two(aligned_data)
            hierarchy.append(lod_k)
            current_data = lod_k
            
        texture_hierarchies[brick_id] = hierarchy
        
    return bricks, texture_hierarchies

def merge_textures(bricks, texture_hierarchies, max_levels):
    """
    Merges adjacent subvolumes into shared textures at coarser levels.
    """
    # Level 0: No merging, each brick has own texture
    # Level k > 0: 8 adjacent subvolumes share one texture
    for level in range(1, max_levels):
        # Group bricks into 2x2x2 blocks
        blocks = group_into_2x2x2_blocks(bricks)
        for block in blocks:
            # Merge textures from 8 bricks in block for this level
            merged_texture = merge_8_bricks_textures(block, level, texture_hierarchies)
            assign_shared_texture(block, level, merged_texture)

def adapt_boundary_textures(bricks, texture_hierarchies):
    """
    Adapts finer textures at boundaries with coarser neighbors.
    """
    for brick in bricks:
        neighbors = get_adjacent_bricks(brick)
        for neighbor in neighbors:
            if neighbor.level < brick.level:
                # Only adapt the finer level (brick)
                boundary_voxels = get_boundary_voxels(brick, neighbor)
                
                # Determine number of voxels to adapt based on boundary position
                if boundary_is_at_voxel_center(brick, neighbor):
                    num_voxels = 1
                else:
                    num_voxels = 2
                    
                # Interpolate/copy from coarser neighbor to finer brick
                for i in range(num_voxels):
                    voxel = boundary_voxels[i]
                    source_value = get_value_from_coarser_texture(neighbor, voxel.coord)
                    if voxel.index_is_even():
                        voxel.value = source_value # Copy
                    else:
                        voxel.value = interpolate(source_value, neighbor) # Interpolate

def correct_opacity(transfer_function, level):
    """
    Applies opacity correction formula for subsampled textures.
    """
    if level == 0:
        return transfer_function
    
    alpha_0 = transfer_function.opacity
    # Formula: alpha' = 1 - (1 - alpha_0)^2
    alpha_prime = 1.0 - (1.0 - alpha_0)**2
    
    new_transfer_function = TransferFunction(
        color=transfer_function.color,
        opacity=alpha_prime
    )
    return new_transfer_function

def render_brick_with_clipping(brick, camera, texture_hierarchy):
    """
    Renders a brick using polygon clipping for level transitions.
    """
    polygons = []
    
    # Standard ray casting or slice projection
    slices = project_slices(brick, camera)
    
    # Check for level transitions with neighbors
    neighbors = get_adjacent_bricks(brick)
    for neighbor in neighbors:
        if neighbor.level != brick.level:
            # Case 1: Coarser to Finer (Neighbor is coarser)
            if neighbor.level < brick.level:
                # Clip even-slice i in coarser brick with perspective projection 
                # of odd-slice i+1 from finer brick
                clipped_poly = clip_even_slice_with_odd_projection(
                    neighbor, brick, slice_index=i
                )
                polygons.append(clipped_poly)
                
            # Case 2: Finer to Coarser (Neighbor is finer)
            elif neighbor.level > brick.level:
                # Reconstruct odd-slice i+1 in coarser brick and clip 
                # with perspective projection of even-slice i from finer brick
                reconstructed_slice = reconstruct_odd_slice(neighbor, brick)
                clipped_poly = clip_reconstructed_slice_with_even_projection(
                    neighbor, brick, reconstructed_slice, slice_index=i
                )
                polygons.append(clipped_poly)
                
    # Sort polygons to minimize state changes
    polygons.sort(key=lambda p: p.opacity)
    
    # Render polygons
    for poly in polygons:
        render_polygon(poly)
        
    # Render remaining slices
    render_slices(slices)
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

*   **Memory Complexity**: Significantly reduces texture memory usage. On the "engine" dataset, 4 levels of detail reduced memory to 29% of original [S2, S3]. Using 2 levels reduced it to 57% [S2, S3]. For upper two slabs at full resolution, 64% memory was used; for one slab, 37% [S3].
*   **Performance**: Reduces texture lookups. On the "engine" dataset, 4 LODs reduced lookups to 32% of original [S2, S3]. Full resolution took ~2 seconds/frame; LOD took 0.5 seconds/frame [S3].
*   **Overhead**: Clipping overhead is less than 0.1 seconds [S3]. Texture adaptation takes ~0.2 seconds [S3]. Average 2500 clipping operations per frame, up to 5500 in worst case (diagonal view) [S3].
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
