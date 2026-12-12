# STEVE (Space-Time-Enclosing Volume Extraction)

Also called: 4D Simplicial Isosurfacing, 4D protomesh-based iso-hypersurface construction, Weigle and Banks

## Overview
STEVE is a 4D protomesh-based iso-hypersurface construction algorithm that generates tetrahedral meshes representing the envelope of all isosurfaces swept by an isovalue in 4D volumetric data [S1, unofficial][S2]. It solves the problem of extracting continuous hypersurfaces from discretized 4D spaces by transforming boundary cube octants into tetrahedrons, specifically handling topological ambiguities to prevent accidental rifts in the final geometry [S1, unofficial]. Unlike sibling methods that rely on large lookup tables for specific configurations, STEVE uses a single 4D building block and a constraint-based scheme on simplicial meshes, making it scalable to higher dimensions where table-based approaches become computationally infeasible [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 4D scalar field (toxels) defined on a hypercubic grid, an isovalue $\psi$, and a resolution mode (high or low) [S1, unofficial].
*   **Output:** A tetrahedral mesh representing the iso-hypersurface envelope [S1, unofficial][S2]. Specifying a time value $t$ extracts a specific 3D isosurface from the 4D tetrahedral mesh [S2].

**Data Structures:**
*   **Pentatopes:** Each hypercube is decomposed into 192 pentatopes (4-simplexes) [S1, unofficial][S2].
*   **Vector Paths:** The algorithm stores 192 directed vector paths to define simplex orientations, reduced to half due to $\oplus/\ominus$-symmetry [S1, unofficial].
*   **Normal Vectors:** Normalized normal vectors are attached to the centers of oriented $(N-1)$-simplices, with all components positive and pointing to the exterior of the enclosed $N$-dimensional regions [S1, unofficial].

**Steps:**
1.  **Decomposition:** Decompose each hypercubic cell in the 4D grid into 192 pentatopes [S2].
2.  **Boundary Processing:** Process the set of initially identified octants of boundary cubes where the scalar field crosses $\psi$ [S1, unofficial].
3.  **Protomesh Construction:** Transform the identified octants into tetrahedrons using a single 4D building block and a constraint-based scheme to extract $(d-1)$-dimensional simplices from $d$-simplices [S1, unofficial][S2].
4.  **Ambiguity Resolution:** Handle topological ambiguities inherent in discretized 4D spaces to prevent accidental rifts in the final hypersurfaces [S1, unofficial].
5.  **Propagation:** Propagate information about the interior/exterior of the enclosed 4D regions to the final results [S1, unofficial].
6.  **Resolution Selection:** Apply the selected resolution mode (high or low) to the generated polytopes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def steve_extract(toxels, isovalue, resolution_mode='high', time_value=None):
    """
    Extracts 4D iso-hypersurface using STEVE.
    
    Args:
        toxels: 4D array of scalar values.
        isovalue: The threshold value for extraction.
        resolution_mode: 'high' or 'low' for polytope decomposition.
        time_value: Optional 3D slice time to extract from the 4D mesh.
        
    Returns:
        tetrahedrons: List of tetrahedrons forming the hypersurface.
    """
    # Step 1: Decompose each hypercubic cell into 192 pentatopes [S2].
    # Not given in the sources: specific pentatope vertex indexing scheme.
    pentatopes = decompose_hypercubes(toxels.shape)
    
    # Step 2: Identify boundary cubes crossing isovalue and their enclosed octants [S1, unofficial].
    # Not given in the sources: exact octant identification logic.
    octants = identify_boundary_octants(toxels, isovalue)
    
    # Step 3: Transform octants to tetrahedrons using a single 4D building block [S1, unofficial].
    # Applies constraint-based scheme to extract (d-1)-simplices from d-simplices [S2].
    tetrahedrons = transform_octants_to_tetrahedrons(octants, resolution_mode)
    
    # Step 4: Handle topological ambiguities to prevent accidental rifts [S1, unofficial].
    # Weak connectivity (vertex/edge contact) yields two disjunct hypersurface segments [S1, unofficial].
    tetrahedrons = resolve_ambiguities(tetrahedrons)
    
    # Step 5: Propagate interior/exterior region information to final results [S1, unofficial].
    # Normal vectors attached to (N-1)-simplex centers point exterior with positive components [S1, unofficial].
    
    # Step 6: Extract specific 3D isosurface if time_value is provided [S2].
    if time_value is not None:
        tetrahedrons = slice_by_time(tetrahedrons, time_value)
        
    return tetrahedrons

def decompose_hypercubes(shape):
    # Not given in the sources: implementation of the fixed 192-pentatope decomposition.
    return []

def identify_boundary_octants(toxels, isovalue):
    # Not given in the sources: logic to identify enclosed octants of boundary cubes.
    return []

def transform_octants_to_tetrahedrons(octants, resolution_mode):
    # Not given in the sources: transformation logic using the single 4D building block.
    return []

def resolve_ambiguities(tetrahedrons):
    # Not given in the sources: logic to handle disjunct hypersurface segments from weak connectivity.
    return tetrahedrons

def slice_by_time(tetrahedrons, time_value):
    # Standard operation [G]: filter tetrahedrons intersecting the specified time slice.
    return [t for t in tetrahedrons if t.intersects_time(time_value)]
```

**Parameters:**
*   **Isovalue:** The scalar value at which the hypersurface is extracted [S1, unofficial][S2].
*   **Resolution Mode:** User-selectable between 'high' and 'low' resolution decomposition of generated polytopes [S1, unofficial].
*   **Time Value (Optional):** If a specific 3D isosurface is needed from the 4D tetrahedral mesh, a time value is specified [S2].

**Edge Cases and Pitfalls:**
*   **Topological Ambiguities:** Discretized 4D spaces allow for two different global treatments of ambiguities; improper treatment leads to accidental rifts in the final hypersurfaces [S1, unofficial].
*   **Weak Connectivity:** Toxels in direct contact only through a single vertex or edge result in two disjunct hypersurface segments (two tetrahedrons each) because the initial cyclic vector paths form two disjunct sets with four cyclic paths each [S1, unofficial].
*   **Overhead:** The initial decomposition of each hypercube into 192 pentatopes leads to significant computational and storage overhead [S2].

## Subtopics

### [Dimension-Lifting Interval Volume Extraction](18417-dimension-lifting-interval-volume-extraction.md)
A technique that generates interval volume cases by treating the range of a scalar field as an extra dimension, projecting $(d + 1)$-dimensional isosurface cases onto $d$-dimensional interval volume cases. It generalizes iso-surface techniques to form a holistic model of data properties, enabling volume dataset segmentation and tracking topological changes such as the creation, splitting, and merging of surfaces in volumetric and time-varying datasets.

## Operating characteristics
*   **Time and Memory Complexity:** The number of directed paths grows with dimension $N$ as $\prod_{k=2}^N 2k$ [S1, unofficial]. For 4D, this requires storing 192 paths (96 due to symmetry) [S1, unofficial]. In contrast, the number of templates for Multi-Cell Approach (MCA) grows as $2^{2^N}$ [S1, unofficial]. This makes STEVE significantly more memory-efficient than table-based methods in higher dimensions [S1, unofficial].
*   **Measured Performance:** For a $50 \times 50 \times 50 \times 50$ toxel data set with an iso-value of 1, STEVE in high resolution 'mixed' mode generated 129,563 tetrahedrons [S1, unofficial].
*   **Strengths:** Scalability to higher dimensions (e.g., 5D, 6D) where template-based methods fail due to exponential growth in configuration space, and robust handling of topological ambiguities to ensure continuous surfaces [S1, unofficial].
*   **Limitations:** Significant overhead due to the decomposition of each hypercube into 192 pentatopes, and the resulting meshes can be very dense [S2].
*   **When to Use:** When extracting hypersurfaces from 4D (or higher) volumetric data where topological continuity is critical and table-based methods are infeasible, such as 4D shape characterization, continuous transmutation visualization, and freezeout hypersurface extraction in relativistic heavy-ion physics [S1, unofficial].
*   **When Not to Use:** For 3D data where simpler methods like Marching Cubes are sufficient and more efficient, or for applications requiring very low memory footprint where the 192 pentatope decomposition overhead is prohibitive [S2].

## Background
STEVE (Space-Time-Enclosing Volume Extraction) was introduced by Weigle and Banks as a 4D protomesh-based iso-hypersurface construction algorithm [S1, unofficial][S2]. It was developed to address the limitations of table-based hypersurface generators (like MCA) in higher dimensions, where the number of required templates grows exponentially as $2^{2^N}$ [S1, unofficial]. The algorithm is used in fields such as accelerator physics for 4D transverse phase space characterization, relativistic heavy-ion physics for freezeout hypersurface extraction, and continuous transmutation visualization [S1, unofficial]. Initial work was supported by the Department of Energy under contract W-7405-ENG-36 [S1, unofficial].

## Sources
[S1] STEVE - Space-Time-Enclosing Volume Extraction, https://arxiv.org/abs/1302.5683, fetched 2026-10-27 (unofficial)
[S2] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
