# Level-of-Detail Joining and Stitching

Also called: Seamless Level-of-Detail Joining

## Overview
Level-of-Detail Joining and Stitching is a family of techniques for eliminating geometric discontinuities (cracks) and visual artifacts at the boundaries between adjacent volumetric or mesh data structures that differ in resolution or representation [S1, unofficial]. It solves the problem where standard surface extraction algorithms produce visible gaps or seams when rendering hierarchical grids or neural representations with varying local densities [G]. Unlike sibling methods that rely on frequency-domain decomposition or global mesh simplification, this family focuses on local boundary handling, vertex adjustment, or feature fusion to ensure topological and visual continuity [S1, unofficial].

## Shared principles
Builds on the hierarchy generation and scaling mechanisms described in [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md).

## Subtopics

### [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md)
Multi-resolution MC with Vertex Adjustment extracts crack-free isosurfaces from Adaptive Mesh Refinement (AMR) data by adjusting the vertices of finer-level triangulations to align with coarse-level geometry. It resolves geometric discontinuities that occur at resolution boundaries. Unlike methods that snap vertices to a coarse grid, this approach moves fine vertices to lie on the line segments defined by the coarse edges.

### [Transition Cell Stitching](23916-transition-cell-stitching.md)
Transition Cell Stitching eliminates cracks between adjacent voxel terrain blocks of differing resolutions during isosurface extraction. It solves the problem where standard Marching Cubes produces visible gaps along block boundaries because the coarse mesh fails to capture topological features present in the fine mesh. Unlike height-based terrain stitching, which is robust, voxel-based stitching must handle arbitrary volumetric topographies. The method sets itself apart by reducing the complexity of handling the interface from ~1.2 million cases to 512 cases per transition cell, avoiding the need for massive lookup tables.

### [Scene Stitching](24079-scene-stitching.md)
Scene stitching concatenates multiple large-scale scenes by aligning them at boundaries and fusing feature descriptors. It creates diverse, large-scale environments from discrete blocks without full retraining. It operates in feature space rather than geometry, differing from [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md) and [Transition Cell Stitching](23916-transition-cell-stitching.md).

### Seamless Level-of-Detail Joining
#### definition
- [S1, unofficial] A method for seamlessly joining voxel-based terrain meshes of different levels of detail, establishing a transition structure that simplifies triangulation and eliminates shading artifacts.
#### step
- [S1, unofficial] Follow design concepts similar to those behind Marching Cubes but operate on a different arrangement of voxel data to create the transition structure.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_transition_cell(full_res_face_samples, half_res_samples, isovalue):
    """
    Processes a transition cell between full and half resolution blocks.
    """
    left_triangles = triangulate_9_sample_cell(full_res_face_samples, isovalue)
    right_triangles = triangulate_8_sample_cell(half_res_samples, isovalue)
    return left_triangles + right_triangles

def triangulate_9_sample_cell(samples, isovalue):
    """
    Triangulates a cell with 9 samples using D8 equivalence classes.
    """
    case_index = 0
    for i, s in enumerate(samples):
        if s > isovalue:
            case_index |= (1 << i)
    canonical_index = find_canonical_9_sample_case(case_index)
    # Sources do not provide the exact triangulation data for all 73 classes.
    triangles = get_9_sample_triangles(canonical_index)
    return triangles

def find_canonical_9_sample_case(case_index):
    """
    Applies D8 symmetries to a 3x3 grid case index and returns the minimum.
    """
    grid = [(case_index >> i) & 1 for i in range(9)]
    symmetries = [
        [0,1,2,3,4,5,6,7,8],
        [2,1,0,5,4,3,8,7,6],
        [6,7,8,3,4,5,0,1,2],
        [8,7,6,5,4,3,2,1,0],
        [2,5,8,1,4,7,0,3,6],
        [6,3,0,7,4,1,8,5,2],
        [8,5,2,7,4,1,6,3,0],
        [0,3,6,1,4,7,2,5,8]
    ]
    min_index = case_index
    for perm in symmetries:
        new_index = 0
        for i, p in enumerate(perm):
            if grid[p]:
                new_index |= (1 << i)
        if new_index < min_index:
            min_index = new_index
    return min_index

def get_9_sample_triangles(canonical_index):
    """
    Returns triangles for the 73 equivalence classes.
    """
    # Sources do not provide the exact lookup table data.
    return []

def triangulate_8_sample_cell(samples, isovalue):
    """
    Standard modified Marching Cubes for 8 samples.
    """
    case_index = 0
    for i, s in enumerate(samples):
        if s > isovalue:
            case_index |= (1 << i)
    # Sources do not provide the exact lookup table data.
    return []
```

## Background
The method was introduced in the report "Voxel-Based Terrain for Real-Time Virtual Simulations" [S1, unofficial]. It addresses the limitations of traditional height-field terrain rendering by enabling complex volumetric topographies while maintaining real-time performance through hierarchical resolution [G]. The method established the transition cell concept to handle boundaries between full and half-resolution blocks, reducing the combinatorial complexity of triangulation cases [S1, unofficial].

## Sources
[S1] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
