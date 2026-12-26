# CSG and Inter-object Intersection

Also called: Solid Voxel CSG

## Overview
CSG and Inter-object Intersection performs general Constructive Solid Geometry (CSG) operations by voxelizing each object into a separate slicemap and rendering them over one another using GPU blending to achieve the desired boolean operation [S1, unofficial]. It differs from its parent [CSG Model Voxelization](2497-csg-model-voxelization.md) by operating on pre-voxelized data structures rather than rendering slicemaps with blending, and from [SDF-based Voxelization](6595-sdf-based-voxelization.md) by relying on image-space rasterization and frame buffer logical operations rather than distance field evaluation [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of polygonal meshes representing the objects to be combined.
*   **Outputs:** A voxel grid (slicemap) representing the boolean result of the CSG operation.

**Data Structures:**
*   **Slicemap:** A 2D texture or frame buffer region representing a single slice where pixel values encode the presence of geometry [S1, unofficial]. The bit-depth or channel usage depends on the CSG tree complexity, with single-pass methods typically limited to 8 primitives per color component [S2].

**Steps:**
1.  **Voxelize Each Object:** Render each object in the CSG operation into a separate slicemap [S1, unofficial].
2.  **Blend for Boolean Operation:** Render the first object's slicemap over the second, blending with the desired boolean operation using GPU logical operations (AND, OR, XOR) [S1, unofficial][S2].
3.  **Handle CSG Trees:** For complex CSG trees, store intermediate results, requiring $\log^* n$ storage where $n$ is the height of the tree [S1, unofficial].
4.  **Recover Volume (Optional):** Compute the density of the resulting voxel grid to rapidly recover the intersection's volume for collision detection or haptic feedback [S1, unofficial].

**Formulas:**
*   Storage for CSG trees: $\log^* n$, where $n$ is the tree height [S1, unofficial].
*   Boolean blending: Pixel-wise logical operations (e.g., $P_{out} = P_A \lor P_B$ for union, $P_{out} = P_A \land P_B$ for intersection, $P_{out} = P_A \oplus P_B$ for XOR) [S2].

**Parameters:**
*   **Voxel Resolution:** The method works at a precision of several billion ($10^9$) voxels in real-time [S1, unofficial].
*   **Blending Function:** Determined by the CSG operator (e.g., logical OR for Union, logical AND for Intersection, XOR for difference) [S2].

**Edge Cases and Pitfalls:**
*   **CSG Tree Depth:** Standard single-pass methods are limited by frame buffer bit-depth, typically handling only 8 primitives per component [S2].
*   **Precision:** The computational cost is directly linked to voxelization resolution; artifacts may occur if the resolution is insufficient for complex intersections [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def perform_csg_intersection(meshes, boolean_op, resolution):
    """
    Performs CSG boolean operation on a list of meshes using GPU slicemaps.
    :param meshes: List of polygonal meshes.
    :param boolean_op: String indicating the operation ('union', 'intersect', 'xor', 'difference').
    :param resolution: Resolution of the voxel grid.
    :return: 2D grid representing the boolean result.
    """
    # Step 1: Voxelize each object into a separate slicemap
    slicemaps = []
    for mesh in meshes:
        slicemap = create_empty_grid(resolution)
        rasterize_mesh_to_grid(mesh, resolution, slicemap)
        slicemaps.append(slicemap)
        
    # Step 2: Blend slicemaps according to boolean operation
    result = slicemaps[0]
    for i in range(1, len(slicemaps)):
        result = apply_boolean_blend(result, slicemaps[i], boolean_op)
        
    return result

def create_empty_grid(resolution):
    """Initializes a 2D grid of zeros representing an empty slicemap."""
    return [[0] * resolution for _ in range(resolution)]

def rasterize_mesh_to_grid(mesh, resolution, grid):
    """
    Renders a mesh to a 2D binary grid using standard GPU rasterization.
    Fills grid cells intersected by the mesh geometry with 1.
    """
    # Standard GPU rasterization step: draw mesh, write 1 to fragment buffer where geometry exists
    for cell in mesh.intersected_cells(resolution):
        grid[cell.y][cell.x] = 1

def apply_boolean_blend(grid_a, grid_b, op):
    """
    Applies bitwise logical operations to combine two slicemaps.
    """
    result = create_empty_grid(len(grid_a))
    for y in range(len(grid_a)):
        for x in range(len(grid_a[0])):
            a = grid_a[y][x]
            b = grid_b[y][x]
            if op == 'union':
                result[y][x] = a | b
            elif op == 'intersect':
                result[y][x] = a & b
            elif op == 'xor':
                result[y][x] = a ^ b
            elif op == 'difference':
                # A - B = A AND (NOT B)
                result[y][x] = a & (1 - b)
            else:
                raise ValueError(f"Unsupported boolean operation: {op}")
    return result
```

## Subtopics

### Solid Voxel CSG
Solid Voxel CSG performs Constructive Solid Geometry (CSG) operations directly on voxel grids of identical dimensions, specifically computing the exclusive OR (XOR) of multiple input grids to retain only voxels unique to each grid while removing overlaps [S1, unofficial]. It differs from its parent [CSG and Inter-object Intersection](4703-csg-and-inter-object-intersection.md) by operating on pre-voxelized data structures rather than rendering slicemaps with blending [S1, unofficial]. Choose this when combining multiple pre-voxelized grids requires overlap removal [S1, unofficial].

### [Constructive Solid Geometry (CSG) Boolean Operations](11752-constructive-solid-geometry-csg-boolean-operations.md)
Computes boolean combinations (union, subtract, intersect, xor, stencil) of two polygonal meshes by partitioning space and clipping polygon sets against each other's BSP trees [G]. Unlike voxel-based methods such as [Solid Voxel CSG](7222-csg-and-inter-object-intersection-solid-voxel-csg.md), this approach operates directly on polygonal meshes, avoiding grid quantization but requiring robust plane tests [G]. Choose this when exact arithmetic without grid quantization is required [G].

### Multi-Pass Voxelization for Large CSG Trees
An iterative approach to voxelize CSG trees larger than the frame buffer bit-depth limit (e.g., >8 primitives) by repeatedly voxelizing subtrees of at most 8 primitives and replacing the subtree with the resulting volume primitive [S2]. It differs from the basic single-pass method by allowing arbitrary tree depth through iterative reduction [S2]. Choose this when the CSG tree exceeds the hardware's single-pass bit-depth capacity [S2]. Pitfall: Texture memory pressure; multiple intermediate volumes may need to be stored simultaneously, causing swapping [S2]. Mitigation: Choose the subtree with the most volume primitives to replace old volumes with new ones [S2]. Complexity: Extra traffic between frame buffer and texture memory, but overhead is small as it is a fast direct cache operation [S2].

### Region-Based Dynamic Voxelization
A technique to apply voxelization on-the-fly to only a region of interest (e.g., viewing region) to avoid low resolution caused by large volume spaces, enabling multi-resolution rendering [S2]. It differs from global voxelization by focusing on a sub-region [S2]. Choose this when large volume spaces would cause low resolution, requiring on-the-fly voxelization of a region of interest [S2]. Pitfall: Parity error in XOR operations; if slicing starts from the front face of a subregion rather than the outside, parity is not guaranteed [S2]. Mitigation: Generate a "0th slice" by drawing all primitives with XOR to establish initial parity, then carry this state over to subsequent slices [S2].

### Blended CSG Volume Rendering
A method to generate blended images for CSG models involving volume data sets by using the binary voxelization result as a 3D mask to extract the volumetric portion of the model [S2]. It differs from binary CSG by incorporating intensity values from volume data [S2]. Choose this when visualizing CSG models that contain internal volume data (e.g., CT scans) [S2]. Steps: Render volumetric primitives individually and combine with logical OR; then extract the region within the CSG model using the binary mask with logical AND [S2]. Pitfall: Background color; a white background must be used when drawing slices for volumetric primitives to avoid parts of the binary volume being removed by the AND operation [S2].

### CSG Terrain Deformation
A method for destructible terrain or dynamic modification using Constructive Solid Geometry (CSG) operations on large volumes of voxels defined by predefined geometric volumes [S3, unofficial]. It differs from standard CSG intersection by applying modifications directly to an existing voxel world grid [S3, unofficial]. Choose this for interactive terrain destruction or dynamic volume modification [S3, unofficial]. Steps: Define a geometric volume for the modification (e.g., a cylinder for a laser beam), check every cell in the relevant section of the base voxel grid against this volume, and remove or modify voxels that intersect with the volume [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Real-time performance is achieved, with costs directly linked to voxelization resolution rather than input geometry complexity [S1, unofficial]. Multi-pass approaches add overhead for texture memory transfers, but this is described as fairly small [S2].
*   **Memory Complexity:** Depends on the number of intermediate volumes stored [S2]. For large CSG trees, multi-pass methods may require significant texture memory, potentially causing swapping [S2]. Single-pass methods are limited by frame buffer bit-depth (e.g., 8 primitives per channel) [S2].
*   **Performance:** Works at a precision of several billion ($10^9$) voxels in real-time [S1, unofficial].
*   **Strengths:** Simple implementation, low dependence on input geometry complexity, rapid volume recovery for collision/haptics [S1, unofficial].
*   **Limitations:** Limited by frame buffer bit-depth for single-pass; texture memory pressure for multi-pass; potential artifacts at low resolutions [S1, unofficial][S2].
*   **When to Use:** Real-time CSG modeling, collision detection, haptic feedback, visualization of large CT scans [S1, unofficial][S2].
*   **When Not to Use:** When exact arithmetic is required without grid quantization (use [Constructive Solid Geometry (CSG) Boolean Operations](11752-constructive-solid-geometry-csg-boolean-operations.md) instead) [G].

## Background
The method was introduced in the context of single-pass GPU solid voxelization and its applications, specifically for testing object penetration and performing CSG operations [S1, unofficial]. It leverages the compactness of slicemaps and the ability to estimate normals to compensate for binary information loss, enabling real-time visualization of large volume data sets (e.g., $1024^3$ CT scans) that would otherwise stall the pipeline with texture transfers [S1, unofficial]. The multi-pass and region-based extensions were developed to overcome frame buffer bit-depth limitations and resolution issues in large spatial regions [S2].

## Sources
[S1] Single-pass GPU Solid Voxelization and Applications, https://inria.hal.science/inria-00345291, fetched 2026-10-26 (unofficial)
[S2] Fast CSG voxelization by frame buffer pixel mapping, https://doi.org/10.1145/353888.353896, fetched 2026-11-04
[S3] How are voxel terrain engines made?, https://gamedev.stackexchange.com/questions/16563/how-are-voxel-terrain-engines-made, fetched 2026-10-27 (unofficial)
