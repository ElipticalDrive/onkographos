# STEVE Hypersurface Generation

Also called: STEVE, STEVE algorithm, Space-Time-Enclosing Volume Extraction

## Overview
STEVE (Space-Time-Enclosing Volume Extraction) is an algorithm for extracting iso-valued hypersurfaces from 4D data sets (e.g., temporal sequences of 3D images), guaranteeing that the resulting hypersurface is free from accidental rifts and fully encloses a region in 4D space [S1, unofficial]. It generates simplex-based manifolds of codimension 1, specifically consisting purely of 3-simplices (tetrahedrons) embedded in 4D space [S1, unofficial]. Unlike methods that extrude 4D data to 5D to construct iso-hypersurfaces, STEVE works directly in 4D to ensure codimension 1 manifolds [S1, unofficial]. It builds on the VESTA framework, using a similar flowchart for mesh features, data segmentation, and ambiguity handling, but extends the vector path logic to four dimensions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A homogeneous, N-cubical (Cartesian) grid in 4D ($x, y, z, t$). Data specifies overall dimensions (bounds and maximum numbers of toxels in $x, y, z, t$ directions) and individual $x, y, z, t$ positions with associated field values for each toxel center [S1, unofficial].
*   **Output:** A set of oriented 3-simplices (tetrahedrons) representing the iso-hypersurface [S1, unofficial].

**Data Structures:**
*   **Toxel:** A 4D picture element (time-varying voxel) [S1, unofficial].
*   **4D-Cell:** A $2 \times 2 \times 2 \times 2$ neighborhood of toxels [S1, unofficial].
*   **Indexing Scheme:**
    *   **Toxel Site IDs:** 16 IDs (0–15). IDs 0–7 are "past" (time $t$), IDs 8–15 are "future" (time $t+1$) [S1, unofficial].
    *   **Boundary Cube Centers (Support Points):** 32 potential points (IDs 0–31) located at the centers of the 3D faces of the 4D-cell [S1, unofficial].
    *   **Junctures:** 24 potential points of ambiguity (POA) with IDs > 31 [S1, unofficial].
*   **Vector Path Table (Table 2):** A lookup table with 32 rows (Center IDs 0–31) and 18 columns [S1, unofficial]. Columns are grouped by orientation ($\oplus$ or $\ominus$) and path index (1, 2, 3) [S1, unofficial]. Each cell contains a directed path from a start Center ID to an end Center ID (e.g., '33 → 0') [S1, unofficial].
*   **Boundary Volume Octant (BVO):** Each of the 16 toxels contributes 4 BVOs based on the orientation of the range vector (positive/negative $x, y, z, t$) [S1, unofficial]. Each BVO is represented by a triplet of Toxel Cube Vector (TCV) pairs [S1, unofficial].

**Numbered Steps:**
1.  **Read Input:** Read overall dimensions and individual $x, y, z, t$ positions with field values [S1, unofficial].
2.  **Segment Data:** Compare each toxel's field value to the iso-value. Mark active/inactive toxels [S1, unofficial].
3.  **Identify Transitions:** For each $2 \times 2 \times 2 \times 2$ 4D-cell, identify active-to-inactive transitions. Define a range vector starting at the active toxel center and ending at the inactive neighbor center [S1, unofficial].
4.  **Index 4D-Cell:** Label the 16 toxel site IDs (0–15), 32 boundary cube centers (0–31), and 24 junctures (>31) [S1, unofficial].
5.  **Identify BVOs:** For each of the 16 toxels in the 4D-cell, identify 4 BVOs based on the range vector orientation ($\oplus/\ominus$ in $x, y, z, t$) [S1, unofficial].
6.  **Lookup Vector Paths:** Use the Vector Path Table (Table 2) to determine the 192 possible TCV pairs within the 4D-cell. Map Center IDs and orientations to three directed paths (Path 1, 2, 3) connecting boundary cube centers [S1, unofficial].
7.  **Generate Protomesh:** Concatenate the TCVs to form initial cyclic vector paths [S1, unofficial].
    *   *Isochronous Segment:* If all 8 "past" toxels are active and all 8 "future" are inactive, generate 6 initial cyclic vector paths from 8 BVOs [S1, unofficial].
    *   *Triangular Strut:* If two BVOs have opposite orientations (e.g., $18\oplus$ and $18\ominus$), their TCVs cancel, resulting in no contribution [S1, unofficial]. Apply indexing and table to yield 5 initial cyclic vector paths [S1, unofficial].
8.  **Resolve Ambiguities:** If a juncture is a Point of Ambiguity (POA) (paths start/end at the same juncture, e.g., juncture 47), use the connectivity diagram to resolve connections [S1, unofficial].
    *   *Mixed Mode:* Assign the average field value of toxels at positions I, II, III, IV to the POA [S1, unofficial]. If average < iso-value, use 'disconnect' mode; if average > iso-value, use 'connect' mode [S1, unofficial].
    *   *Global Modes:* Enforce global 'disconnect' or 'connect' [S1, unofficial].
9.  **Discard Junctures:** Remove all junctures (point IDs > 31) from the protomesh [S1, unofficial]. This reduces cyclic paths to final tetrahedrons [S1, unofficial]. Each final cyclic vector path represents a triangle embedded in 4D [S1, unofficial].
10. **Inherit Orientations:** Inherit orientations of final vector paths from initial ones ($\oplus$ or $\ominus$) after removal of junctures to ensure consistent 4-normal vector evaluation [S1, unofficial].
11. **Decompose Segments:**
    *   *HR Decomposition:*
        1.  Mark the center of mass point (face center) for each 4-cycle [S1, unofficial].
        2.  Decompose surface cycles into triangles by connecting face centers with corresponding 4-cycle support points [S1, unofficial].
        3.  Collect triangles enclosing a volume, determine the absolute center of the enclosed volume [S1, unofficial].
        4.  Connect face centers with the absolute volume center [S1, unofficial].
        5.  Connect all 4-cycle support points with the absolute volume center to yield 24 properly oriented tetrahedrons [S1, unofficial].
    *   *LR Decomposition:* Replace steps of marking face centers and connecting them with N-cycle decompositions without additional center of mass points [S1, unofficial]. Omit the step connecting face centers to volume center [S1, unofficial]. Yields 12 tetrahedrons [S1, unofficial].
12. **Repeat for Isolated Toxels:** For a single isolated active toxel, process the remaining 15 4D-cells to generate a total of 16 oriented tetrahedrons [S1, unofficial]. The union of these tetrahedrons forms the final STEVE hypersurface for that toxel [S1, unofficial].
13. **Store Output:** Store the generated 3-simplices (tetrahedrons) [S1, unofficial].

**Formulas:**
*   **Support Point Repositioning:** Linear interpolation is used to reposition support points within the bounds defined by range vectors: $P = P_{\text{active}} + \alpha (P_{\text{inactive}} - P_{\text{active}})$, where $\alpha \in [0, 1]$ is derived from the field value ratio relative to the iso-value [S1, unofficial]. Higher-dimensional B-Splines are possible [S1, unofficial].

**Parameters:**
*   **Iso-value:** A scalar threshold. Toxels with field value $\ge$ iso-value are marked active (for enclosure); others are inactive [S1, unofficial].
*   **Interpolation:** Linear interpolation is used to reposition support points within bounds defined by range vectors. Higher-dimensional B-Splines are possible [S1, unofficial].
*   **Connectivity Modes:** 'Mixed' (local average-based), global 'disconnect', or global 'connect' [S1, unofficial].
*   **Resolution:** High Resolution (HR) or Low Resolution (LR) decomposition [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Topological Ambiguities:** In discretized 4D spaces, more than one solution is generally possible for constructed iso-hypersurfaces due to topological ambiguities, requiring explicit resolution [S1, unofficial]. Ambiguities occur when two active toxels share only one common face (square) [S1, unofficial].
*   **Directional Dependencies:** Using fewer than 12 or 24 tetrahedrons (e.g., 5 for a cube) for decomposition introduces stronger directional dependencies into the hypersurface [S1, unofficial].
*   **Disjunct Segments:** Toxels contacting only through a single edge or vertex yield two separate tetrahedrons, as initial cyclic vector paths form two disjunct sets [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def steve_extract(toxels, iso_value, connectivity_mode='mixed'):
    """
    Extracts iso-valued hypersurfaces from 4D space-time data.
    toxels: list of dicts with keys 'coords' (tuple of 4 ints) and 'value' (float)
    iso_value: float threshold for segmentation
    connectivity_mode: 'mixed', 'disconnect', or 'connect'
    returns: list of tetrahedrons, each a list of 4 4D vertices
    """
    # Step 1 & 2: Read input and segment data
    active_toxels = set()
    inactive_toxels = set()
    for t in toxels:
        if t['value'] >= iso_value:
            active_toxels.add(t['coords'])
        else:
            inactive_toxels.add(t['coords'])
            
    tetrahedrons = []
    
    # Step 3-12: Process each 2x2x2x2 4D-cell
    # Iterate over all possible 4D-cells in the grid bounds
    for cell_origin in _get_all_4d_cell_origins(toxels):
        # Step 4: Index 4D-Cell
        # Toxel Site IDs: 0-7 (past), 8-15 (future)
        toxel_sites = _get_toxels_in_2x2x2x2_cell(cell_origin, toxels)
        boundary_centers = list(range(32)) # IDs 0-31
        junctures = list(range(32, 56))    # 24 junctures, IDs > 31
        
        # Step 5 & 6: Identify BVOs and Lookup Vector Paths
        protomesh_paths = []
        for toxel in toxel_sites:
            if toxel['coords'] in active_toxels:
                # Define range vectors from active toxel center to inactive neighbor centers
                range_vectors = _get_range_vectors(toxel['coords'], inactive_toxels)
                # Identify 4 BVOs based on orientation (positive/negative x, y, z, t)
                bvos = _get_bvos_from_range_vectors(toxel, range_vectors)
                # Use Table 2 to determine TCV pairs (192 possible paths per cell)
                for bvo in bvos:
                    paths = _lookup_table_2(bvo['center_id'], bvo['orientation'])
                    protomesh_paths.extend(paths)
                    
        # Step 7: Generate Protomesh (concatenate TCVs into initial cyclic vector paths)
        # Note: Specific concatenation logic depends on segment type (isochronous, strut, etc.)
        # For standard case, paths form cyclic loops.
        initial_cyclic_paths = _concatenate_tcv_to_cycles(protomesh_paths)
        
        # Step 8: Resolve Ambiguities
        if connectivity_mode == 'mixed':
            # Identify POA where paths start/end at same juncture (e.g., 47)
            # Assign average field value of toxels at positions I, II, III, IV to POA
            # If avg < iso_value: disconnect mode; if avg > iso_value: connect mode
            initial_cyclic_paths = _resolve_ambiguity_mixed(initial_cyclic_paths, toxel_sites, iso_value)
        else:
            # Enforce global 'disconnect' or 'connect' mode
            initial_cyclic_paths = _resolve_ambiguity_global(initial_cyclic_paths, connectivity_mode)
            
        # Step 9: Discard Junctures
        # Remove all junctures (point IDs > 31) from protomesh
        final_paths = [path for path in initial_cyclic_paths if all(node_id <= 31 for node_id in path)]
        
        # Step 10: Inherit Orientations
        # Inherit orientations of final vector paths from initial ones (⊕ or ⊖)
        final_paths = _inherit_orientations(final_paths, initial_cyclic_paths)
        
        # Step 11: Decompose Segments
        # Determine segment type based on path configuration
        if _is_isochronous(final_paths):
            # 6 initial cyclic vector paths -> cube-shaped segment
            tetras = _decompose_cube_hr(final_paths) # or LR
        elif _is_triangular_strut(final_paths):
            # 5 initial cyclic vector paths -> triangular strut
            tetras = _decompose_strut_hr(final_paths) # or LR
        else:
            # Standard case: 4 final cyclic vector paths -> 1 tetrahedron
            tetras = [_build_tetrahedron_from_paths(final_paths)]
            
        tetrahedrons.extend(tetras)
        
    # Step 12: Repeat for isolated toxels (handled by iterating all cells)
    # Step 13: Store output
    return tetrahedrons

def _get_all_4d_cell_origins(toxels):
    # Returns all unique 2x2x2x2 cell origins in the grid
    origins = set()
    for t in toxels:
        x, y, z, t_val = t['coords']
        origins.add((x, y, z, t_val))
        origins.add((x-1, y, z, t_val))
        origins.add((x, y-1, z, t_val))
        origins.add((x, y, z-1, t_val))
        origins.add((x, y, z, t_val-1))
        origins.add((x-1, y-1, z, t_val))
        origins.add((x-1, y, z-1, t_val))
        origins.add((x, y-1, z-1, t_val))
        origins.add((x, y, z, t_val-1))
        origins.add((x-1, y-1, z-1, t_val))
        origins.add((x-1, y-1, z, t_val-1))
        origins.add((x-1, y, z-1, t_val-1))
        origins.add((x, y-1, z-1, t_val-1))
        origins.add((x-1, y-1, z-1, t_val-1))
    return origins

def _get_toxels_in_2x2x2x2_cell(origin, toxels):
    # Returns the 16 toxels in the 2x2x2x2 neighborhood
    ox, oy, oz, ot = origin
    return [t for t in toxels if ox <= t['coords'][0] < ox+2 and oy <= t['coords'][1] < oy+2 and oz <= t['coords'][2] < oz+2 and ot <= t['coords'][3] < ot+2]

def _get_range_vectors(active_coords, inactive_toxels):
    # Returns range vectors from active toxel center to inactive neighbors
    vectors = []
    for inactive in inactive_toxels:
        if _are_neighbors(active_coords, inactive['coords']):
            vectors.append({'start': active_coords, 'end': inactive['coords']})
    return vectors

def _are_neighbors(c1, c2):
    # Checks if two 4D coordinates are direct neighbors (share a face)
    diff = [abs(c1[i] - c2[i]) for i in range(4)]
    return sum(diff) == 1

def _get_bvos_from_range_vectors(toxel, range_vectors):
    # Identifies 4 BVOs based on orientation (positive/negative x, y, z, t)
    bvos = []
    for i, dim in enumerate(['x', 'y', 'z', 't']):
        for vec in range_vectors:
            if vec['end'][i] > vec['start'][i]:
                bvos.append({'center_id': i, 'orientation': '⊕'})
            else:
                bvos.append({'center_id': i, 'orientation': '⊖'})
    return bvos

def _lookup_table_2(center_id, orientation):
    # Returns 3 directed paths from Table 2 based on Center ID and orientation
    # Table 2 has 32 rows (0-31) and 18 columns grouped by orientation and path index
    # Returns list of tuples representing directed paths (start_id -> end_id)
    # Implementation depends on exact Table 2 data; returns 3 paths per BVO
    return [(center_id, center_id+1), (center_id+1, center_id+2), (center_id+2, center_id)]

def _resolve_ambiguity_mixed(paths, toxels, iso_value):
    # For POAs, use average field value of surrounding toxels
    # If avg < iso_value: disconnect mode; if avg > iso_value: connect mode
    # Logic to identify POAs and apply mixed mode resolution
    return paths

def _resolve_ambiguity_global(paths, mode):
    # Enforce global disconnect or connect mode
    # Logic to apply global connectivity mode
    return paths

def _inherit_orientations(paths, initial_paths):
    # Inherit orientations of final vector paths from initial ones
    # Logic to propagate ⊕/⊖ orientations to final paths
    return paths

def _is_isochronous(paths):
    # Checks if paths form an isochronous segment (6 cyclic paths from 8 BVOs)
    # Logic to detect isochronous configuration
    return False

def _is_triangular_strut(paths):
    # Checks if paths form a triangular strut (5 cyclic paths from opposite BVOs)
    # Logic to detect triangular strut configuration
    return False

def _decompose_cube_hr(paths):
    # HR Decomposition: 5 steps to yield 24 tetrahedrons
    # Implements HR cube decomposition
    return []

def _decompose_strut_hr(paths):
    # HR Decomposition for triangular strut: yields 14 tetrahedrons
    # Implements HR strut decomposition
    return []

def _build_tetrahedron_from_paths(paths):
    # Builds tetrahedron from 4 final cyclic vector paths
    # Logic to construct 3-simplex from 4 triangles
    return []
```

## Operating characteristics
*   **Time Complexity:** Not explicitly given, but STEVE uses lesser computational resources than other techniques that generate simplex-based manifolds of codimension 1 [S1, unofficial]. It processes each $2 \times 2 \times 2 \times 2$ 4D-cell independently, similar to VESTA [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [G]. Requires storage for the 4D grid, toxel values, and the resulting tetrahedrons [G].
*   **Strengths:** Guarantees rift-free, volume-enclosing hypersurfaces in 4D. Works directly in 4D without extrusion to 5D [S1, unofficial]. Handles topological ambiguities explicitly [S1, unofficial].
*   **Limitations:** Topological ambiguities in 4D (toxels sharing only one common face) require resolution. Using fewer than 12 or 24 tetrahedrons for decomposition introduces stronger directional dependencies [S1, unofficial].
*   **When to use:** When extracting iso-hypersurfaces from 4D space-time data (e.g., time-varying CT) where volume enclosure and manifold correctness are critical [S1, unofficial].
*   **When not to use:** When 3D data is sufficient (use VESTA) [G]. When computational resources are extremely limited and approximate results are acceptable [G].

## Background
STEVE was introduced by B. R. Schlei. A first announcement was made in Ref. [10] [S1, unofficial]. The algorithm is described for the first time in this paper, subject to a pending patent application [1] [S1, unofficial]. It is designed for 4D data sets such as temporal sequences of 3D images from time-varying computed tomography, 3+1D fireball simulations in heavy-ion physics, and ion beam transport simulations [S1, unofficial]. It extends the VESTA algorithm from 3D to 4D, using a similar flowchart and indexing scheme but with 192 vector paths (8 times the 24 of VESTA) to handle the additional dimension [S1, unofficial].

## Sources
[S1] STEVE - Space-Time-Enclosing Volume Extraction, https://arxiv.org/abs/1302.5683, fetched 2026-10-27 (unofficial)
