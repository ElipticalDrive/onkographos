# Transition Cell Stitching

Also called: Stitching technique for multiresolution voxel terrain, Transition Cell Stitching for Multiresolution Voxel Terrain

## Overview
Transition Cell Stitching is a method for filling cracks between adjacent terrain blocks of differing resolutions (e.g., half-resolution and full-resolution) in voxel-based terrain [S1, unofficial]. It solves the general crack-filling problem for multiresolution voxel-based surface meshes by reducing the topological complexity from ~1.2 million cases to 512 cases per transition cell, avoiding large lookup tables and cache misses [S1, unofficial]. Unlike [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md) which adjusts vertices, and [Scene Stitching](24079-scene-stitching.md) which may handle scene objects, this method specifically addresses the volumetric topological freedom (e.g., holes tangent to boundaries) that makes voxel stitching vastly more complicated than height-based terrain [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Two adjacent voxel blocks, one at full resolution and one at half resolution.
- Output: A seamless mesh connecting the two blocks, specifically handling the boundary cells.

**Data Structures:**
- **Regular Cell:** Influenced by 8 corner voxels. Triangulated using the modified Marching Cubes algorithm [S1, unofficial].
- **Transition Cell:** A cell in the half-resolution block lying along the border with the full-resolution block. It is topologically equivalent to a cube but has a specific sample layout:
    - **Full-resolution face:** Influenced by 9 voxels (a $3 \times 3$ grid of samples from the full-resolution data).
    - **Half-resolution face:** The opposite face. Its 4 corner samples are identical to the corresponding corners of the full-resolution face.
    - **Lateral faces:** The remaining 4 faces connect the full-resolution face to the half-resolution face [S1, unofficial].

**Parameters:**
- **Transition Cell Width:** The distance between the full-resolution and half-resolution faces. It is a global parameter, normally a large fraction of a full-resolution cell size. A width of zero causes severe shading problems [S1, unofficial].

**Steps:**
1. **Identify Transition Cells:** Locate cells in the half-resolution block that lie along the border with the full-resolution block [S1, unofficial].
2. **Divide Transition Cell:** Divide each transition cell into two smaller cells along a plane parallel to the boundary face between the full-resolution and half-resolution blocks [S1, unofficial].
3. **Triangulate Left Cell:**
    - Use sample values only from the face bordering the full-resolution block.
    - Duplicate the four corner values (A, B, C, D) from this face onto the opposite face of the left cell.
    - This cell has 9 sample values.
    - Handle equivalence classes for the 9-sample transition cell using the dihedral group $D_8$ (rotations and reflections of a square). Cases related by $D_8$ are equivalent [S1, unofficial].
    - If a case does not have an ambiguous half-resolution face and no ambiguous quadrants on the full-resolution face, add an inversion operation (reversing inside/outside state of all 9 samples). The group becomes isomorphic to $D_8 \times \mathbb{Z}_2$, doubling equivalence class sizes [S1, unofficial].
4. **Triangulate Right Cell:**
    - Use the conventional modified Marching Cubes algorithm with only the 8 sample values from the half-resolution data [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def triangulate_transition_cell(transition_cell, full_res_block, half_res_block):
    """
    Triangulates a transition cell by dividing it into two parts.
    
    Args:
        transition_cell: The cell in the half-resolution block at the boundary.
        full_res_block: The adjacent full-resolution voxel block.
        half_res_block: The half-resolution voxel block containing the transition cell.
        
    Returns:
        List of triangles for the transition cell.
    """
    # Step 1: Identify the full-resolution face (9 samples) and half-resolution face (4 corners)
    # The full-resolution face is the one bordering the full_res_block.
    full_res_face_samples = get_9_samples_from_full_res(transition_cell, full_res_block)
    half_res_face_corners = get_4_corners_from_half_res(transition_cell, half_res_block)
    
    # Step 2: Divide the transition cell into left and right cells
    # The division plane is parallel to the boundary face.
    left_cell = create_left_cell(transition_cell)
    right_cell = create_right_cell(transition_cell)
    
    # Step 3: Triangulate the left cell
    # Duplicate the four corner values from the full-resolution face onto the opposite face of the left cell.
    # This results in 9 sample values for the left cell.
    left_cell_samples = full_res_face_samples
    # Duplicate corners to the opposite face (inside the left cell)
    left_cell_samples[0] = full_res_face_corners[0] # Top-left
    left_cell_samples[1] = full_res_face_corners[1] # Top-right
    left_cell_samples[2] = full_res_face_corners[2] # Bottom-left
    left_cell_samples[3] = full_res_face_corners[3] # Bottom-right
    # Note: The exact indexing depends on the sample layout, but the principle is duplication.
    
    # Determine equivalence class using D8 or D8 x Z2
    equivalence_class = determine_equivalence_class(left_cell_samples)
    left_cell_triangles = lookup_triangles_for_equivalence_class(equivalence_class)
    
    # Step 4: Triangulate the right cell
    # Use conventional modified Marching Cubes with 8 sample values from half-resolution data.
    right_cell_samples = get_8_samples_from_half_res(right_cell, half_res_block)
    right_cell_triangles = modified_marching_cubes(right_cell_samples)
    
    # Combine triangles
    all_triangles = left_cell_triangles + right_cell_triangles
    return all_triangles

def determine_equivalence_class(samples):
    """
    Determines the equivalence class for a 9-sample transition cell.
    
    Args:
        samples: List of 9 sample values (inside/outside).
        
    Returns:
        The equivalence class identifier.
    """
    # Check for ambiguous half-resolution face and ambiguous quadrants
    has_ambiguous_half_res_face = check_ambiguous_face(samples, half_res_face_indices)
    has_ambiguous_quadrants = check_ambiguous_quadrants(samples, full_res_face_indices)
    
    if not has_ambiguous_half_res_face and not has_ambiguous_quadrants:
        # Add inversion operation
        # Group is isomorphic to D8 x Z2
        equivalence_class = find_orbit_d8_z2(samples)
    else:
        # Group is D8
        equivalence_class = find_orbit_d8(samples)
        
    return equivalence_class

def find_orbit_d8(samples):
    """
    Finds the orbit of the sample configuration under the dihedral group D8.
    
    Args:
        samples: List of 9 sample values.
        
    Returns:
        The representative of the equivalence class.
    """
    # Generate all 8 transformations (rotations and reflections) of the square
    transformations = generate_d8_transformations()
    orbits = []
    for transform in transformations:
        transformed_samples = apply_transform(samples, transform)
        orbits.append(transformed_samples)
    
    # Return the lexicographically smallest orbit as the representative
    return min(orbits)

def find_orbit_d8_z2(samples):
    """
    Finds the orbit of the sample configuration under D8 x Z2.
    
    Args:
        samples: List of 9 sample values.
        
    Returns:
        The representative of the equivalence class.
    """
    # Generate all 8 transformations (rotations and reflections) of the square
    transformations = generate_d8_transformations()
    orbits = []
    for transform in transformations:
        transformed_samples = apply_transform(samples, transform)
        orbits.append(transformed_samples)
        # Add the inverted case
        inverted_samples = invert_samples(transformed_samples)
        orbits.append(inverted_samples)
        
    # Return the lexicographically smallest orbit as the representative
    return min(orbits)

def invert_samples(samples):
    """
    Inverts the inside/outside state of all samples.
    
    Args:
        samples: List of sample values.
        
    Returns:
        List of inverted sample values.
    """
    return [1 - s for s in samples]

def apply_transform(samples, transform):
    """
    Applies a transformation (rotation/reflection) to the sample configuration.
    
    Args:
        samples: List of sample values.
        transform: The transformation to apply.
        
    Returns:
        List of transformed sample values.
    """
    # Reorder samples according to the transformation
    # This depends on the specific layout of the 9 samples
    transformed_samples = [samples[i] for i in transform.indices]
    return transformed_samples

def generate_d8_transformations():
    """
    Generates the 8 transformations of the dihedral group D8 for a square.
    
    Returns:
        List of transformation objects, each containing indices for reordering samples.
    """
    # Define the 8 transformations (rotations and reflections)
    # This is a simplified representation; actual implementation requires precise index mapping
    transformations = [
        # Identity
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        # Rotation 90 degrees
        [2, 3, 6, 7, 4, 5, 0, 1, 8],
        # Rotation 180 degrees
        [6, 7, 0, 1, 4, 5, 2, 3, 8],
        # Rotation 270 degrees
        [0, 1, 4, 5, 6, 7, 2, 3, 8],
        # Reflection across vertical axis
        [2, 3, 0, 1, 4, 5, 6, 7, 8],
        # Reflection across horizontal axis
        [6, 7, 0, 1, 4, 5, 2, 3, 8],
        # Reflection across main diagonal
        [0, 2, 1, 3, 4, 5, 6, 7, 8],
        # Reflection across anti-diagonal
        [6, 7, 0, 1, 4, 5, 2, 3, 8]
    ]
    return [Transformation(indices) for indices in transformations]

class Transformation:
    def __init__(self, indices):
        self.indices = indices
```

**Edge Cases and Pitfalls:**
- **Cracks:** Rendering blocks of differing resolutions produces cracks along mesh boundaries, even if boundary vertices coincide [S1, unofficial].
- **Topological Freedom:** Voxel-based terrain allows topographies (like holes) that cannot exist in height-based meshes, making stitching more complex [S1, unofficial].
- **Lookup Table Size:** A direct 13-bit/17-bit/20-bit lookup table for transition cells would require dozens of megabytes of storage and cause high data cache misses [S1, unofficial].
- **Shading Problems:** A transition cell width of zero causes severe shading problems [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The method reduces the problem from ~1.2 million cases ($2^{13} + 2^{17} + 2^{20}$) to 512 cases ($2^9$) per transition cell [S1, unofficial].
- **Memory Complexity:** Avoids large lookup tables, reducing memory usage and cache misses [S1, unofficial].
- **Performance:** The reduction in cases leads to better performance due to fewer cache misses [S1, unofficial].
- **Strengths:** Handles general crack-filling for multiresolution voxel-based surface meshes [S1, unofficial].
- **Limitations:** Requires careful handling of equivalence classes and transition cell width [S1, unofficial].
- **When to Use:** When rendering voxel-based terrain with multiple resolutions and needing seamless connections [S1, unofficial].
- **When Not to Use:** When the transition cell width is zero, as it causes severe shading problems [S1, unofficial].

## Background
Transition Cell Stitching was introduced in the paper "Voxel-Based Terrain for Real-Time Virtual Simulations" by Eric Lengyel [S1, unofficial]. It addresses the limitations of existing stitching methods that could only handle restricted voxel maps [S1, unofficial]. The method is particularly relevant for real-time virtual simulations where performance and visual quality are critical [S1, unofficial].

## Sources
[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
