# VESTA

Also called: Marching VESTA, Original VESTA

## Overview
VESTA (Volume-Enclosing Surface exTraction) is a surface extraction method that constructs non-degenerate, closed 3D isosurfaces from voxel data by generating N-cycles from voxel configurations and resolving ambiguities at voxel face junctures to prevent surface holes [S1, unofficial]. Unlike template-based methods such as [Marching Cubes](23845-marching-cubes.md) which may require complex extensions to avoid topological errors, VESTA uses a single building block based on vector decomposition of voxel faces to guarantee a hole-free, volume-enclosing manifold without self-intersections [S1, unofficial]. It operates by connecting boundary face vectors (VFVs) into closed cycles, which are then triangulated, ensuring the surface fully encloses a volume larger than zero [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset on a regular cubic lattice where each voxel holds a scalar field value, and a user-specified isovalue $T_f$ [S1, unofficial].
*   **Output:** A triangular mesh (set of oriented 2-simplices) representing the isosurface [S1, unofficial].

**Data Structures:**
1.  **Voxel Grid:** 3D array of scalar values [S2, unofficial].
2.  **Boundary Face Vectors (VFVs):** For each active voxel, vectors connecting the center of a boundary face to its four edge midpoints (junctures) in counter-clockwise order relative to the perpendicular range vector [S1, unofficial].
3.  **Vector Path Table:** Lookup table mapping Center IDs (0–11) and orientations ($\oplus$/$\ominus$) to path sequences. Stores 24 directed paths; half are stored due to symmetry [S2, unofficial]. Example: ID 0, $\oplus$: $13 \to 0 \to 12$; $\ominus$: $12 \to 0 \to 13$ [S2, unofficial].
4.  **Junctures:** Points where VFVs from adjacent boundary faces meet. A **Point of Ambiguity (POA)** is a juncture with two incoming and two outgoing VFVs [S2, unofficial].

**Parameters:**
*   **Isovalue ($T_f$):** Threshold separating active ($v \ge T_f$) and inactive ($v < T_f$) voxels [S2, unofficial].
*   **Connectivity Mode:** Determines POA resolution. *Global Disconnect* separates shapes at POAs. *Global Connect* joins shapes at POAs. *Mixed* uses local gray-level thresholds to decide per POA [S1, unofficial].
*   **Resolution Mode:** Determines N-cycle ($N>3$) triangulation. *Low (L)* uses antiparallel vector pairs. *High (H)* inserts an average point (center of mass) [S1, unofficial].

**Algorithm Steps:**
1.  **Segmentation:** Classify voxels as active or inactive based on $T_f$ [S2, unofficial].
2.  **Boundary Face Identification:** For each active voxel, identify its six boundary faces. A boundary face exists if the neighbor across that face is inactive [S1, unofficial].
3.  **VFV Definition:** For each boundary face, define four VFVs connecting the face center to the four edge midpoints (junctures) in counter-clockwise order relative to the perpendicular range vector (from active center to inactive neighbor center) [S1, unofficial].
4.  **Cycle Formation (Original VESTA):** Process the entire dataset at once. Connect VFVs from adjacent boundary faces through shared junctures. Attach the origin of one VFV to the tip of another from a neighboring face [S1, unofficial].
5.  **POA Resolution:** At each POA, apply the selected Connectivity Mode to choose the successor VFV, preventing surface tearing [S1, unofficial].
6.  **Cycle Vector Replacement:** Replace connected VFV pairs with single VESTA cycle vectors connecting support points (boundary face centers) [S1, unofficial].
7.  **Cycle Grouping:** Group vectors into closed N-cycles. All cycles are confined to a $2 \times 2 \times 2$ voxel neighborhood at all times [S1, unofficial].
8.  **Displacement (Isosurface Construction):** Move boundary face centers within the bounds of their corresponding range vectors [S1, unofficial].
9.  **Cycle Decomposition:** For 3-cycles, output as triangles. For N-cycles ($N>3$), in L mode insert antiparallel vector pairs to break into 3-cycles preserving orientation. In H mode, calculate the average point of all cycle support points and decompose the N-cycle into triangles using this point [S1, unofficial].
10. **Filtering:** Discard unphysical triangles where corner points have radial or temporal values $< 0$ [S1, unofficial].

**Formulas:**
The total normal vector $d\Sigma_\mu$ for an N-cycle is calculated as the sum of the individual triangle normal vectors $d\sigma^i_\mu$, associated with the average point of the N-cycle [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vesta_extract(volume, isovalue, connectivity_mode, resolution_mode):
    """
    volume: 3D numpy array of scalar values
    isovalue: float, threshold for active voxels
    connectivity_mode: 'disconnect', 'connect', or 'mixed'
    resolution_mode: 'L' or 'H'
    Returns: list of triangles, each triangle is a list of 3 support points (3D coordinates)
    """
    import numpy as np
    from collections import defaultdict

    # Step 1: Segmentation
    active_mask = np.array(volume) >= isovalue
    shape = active_mask.shape
    triangles = []
    
    # Vector Path Table (Center ID -> {oplus: path, minus: path})
    PATH_TABLE = {
        0: {'oplus': [13, 0, 12], 'minus': [12, 0, 13]},
        1: {'oplus': [12, 1, 14], 'minus': [14, 1, 12]},
        2: {'oplus': [15, 2, 12], 'minus': [12, 2, 15]},
        3: {'oplus': [14, 3, 15], 'minus': [15, 3, 14]},
        4: {'oplus': [13, 4, 11], 'minus': [11, 4, 13]},
        5: {'oplus': [11, 5, 10], 'minus': [10, 5, 11]},
        6: {'oplus': [10, 6, 11], 'minus': [11, 6, 10]},
        7: {'oplus': [12, 7, 10], 'minus': [10, 7, 12]},
        8: {'oplus': [13, 8, 9], 'minus': [9, 8, 13]},
        9: {'oplus': [9, 9, 8], 'minus': [8, 9, 9]},
        10: {'oplus': [10, 10, 7], 'minus': [7, 10, 10]},
        11: {'oplus': [11, 11, 6], 'minus': [6, 11, 11]}
    }

    # Step 2 & 3: Boundary Face Identification & VFV Definition
    # Store paths at each juncture: juncture_key -> list of (origin_voxel, face_normal, path_indices)
    juncture_paths = defaultdict(list)
    
    for z in range(shape[0]):
        for y in range(shape[1]):
            for x in range(shape[2]):
                if not active_mask[z, y, x]:
                    continue
                for dz, dy, dx, normal in [(-1,0,0,'z-'), (1,0,0,'z+'), (0,-1,0,'y-'), (0,1,0,'y+'), (0,0,-1,'x-'), (0,0,1,'x+')]:
                    nz, ny, nx = z+dz, y+dy, x+dx
                    if 0 <= nz < shape[0] and 0 <= ny < shape[1] and 0 <= nx < shape[2]:
                        if not active_mask[nz, ny, nx]:
                            # Boundary face found
                            fc = np.array([z, y, x]) + 0.5 + np.array({'z-':[-0.5,0,0],'z+':[0.5,0,0],'y-':[0,-0.5,0],'y+':[0,0.5,0],'x-':[0,0,-0.5],'x+':[0,0,0.5]}[normal])
                            edge_offsets = {'z-': [[0,-0.5,-0.5],[0,0.5,-0.5],[0,0.5,0.5],[0,-0.5,0.5]],
                                            'z+': [[0,0.5,-0.5],[0,-0.5,-0.5],[0,-0.5,0.5],[0,0.5,0.5]],
                                            'y-': [[-0.5,0,-0.5],[0.5,0,-0.5],[0.5,0,0.5],[-0.5,0,0.5]],
                                            'y+': [[0.5,0,-0.5],[-0.5,0,-0.5],[-0.5,0,0.5],[0.5,0,0.5]],
                                            'x-': [[-0.5,0,-0.5],[-0.5,0,0.5],[-0.5,-0.5,0.5],[-0.5,-0.5,-0.5]],
                                            'x+': [[0.5,0,-0.5],[0.5,0,0.5],[0.5,-0.5,0.5],[0.5,-0.5,-0.5]]}
                            junctures = [fc + np.array(off) for off in edge_offsets[normal]]
                            for i in range(4):
                                juncture_key = tuple(junctures[i])
                                juncture_paths[juncture_key].append({
                                    'origin': (z,y,x), 'face': normal, 'juncture': junctures[i], 'index': i
                                })
                    else:
                        # Boundary at edge of grid
                        fc = np.array([z, y, x]) + 0.5 + np.array({'z-':[-0.5,0,0],'z+':[0.5,0,0],'y-':[0,-0.5,0],'y+':[0,0.5,0],'x-':[0,0,-0.5],'x+':[0,0,0.5]}[normal])
                        edge_offsets = {'z-': [[0,-0.5,-0.5],[0,0.5,-0.5],[0,0.5,0.5],[0,-0.5,0.5]],
                                        'z+': [[0,0.5,-0.5],[0,-0.5,-0.5],[0,-0.5,0.5],[0,0.5,0.5]],
                                        'y-': [[-0.5,0,-0.5],[0.5,0,-0.5],[0.5,0,0.5],[-0.5,0,0.5]],
                                        'y+': [[0.5,0,-0.5],[-0.5,0,-0.5],[-0.5,0,0.5],[0.5,0,0.5]],
                                        'x-': [[-0.5,0,-0.5],[-0.5,0,0.5],[-0.5,-0.5,0.5],[-0.5,-0.5,-0.5]],
                                        'x+': [[0.5,0,-0.5],[0.5,0,0.5],[0.5,-0.5,0.5],[0.5,-0.5,-0.5]]}
                        junctures = [fc + np.array(off) for off in edge_offsets[normal]]
                        for i in range(4):
                            juncture_key = tuple(junctures[i])
                            juncture_paths[juncture_key].append({
                                'origin': (z,y,x), 'face': normal, 'juncture': junctures[i], 'index': i
                            })

    # Step 4 & 5: Connect VFVs and resolve POAs
    visited_junctures = set()
    cycles = []
    
    for junc_key, vfv_list in juncture_paths.items():
        if junc_key in visited_junctures: continue
        visited_junctures.add(junc_key)
        
        current_vfv = vfv_list[0]
        cycle_points = [current_vfv['juncture']]
        visited_junctures.add(tuple(current_vfv['juncture']))
        
        while True:
            tip = current_vfv['juncture']
            next_candidates = [v for v in juncture_paths[tuple(tip)] if v['juncture'] == tip]
            
            if not next_candidates: break
            
            if len(next_candidates) > 1:
                same_voxel = [v for v in next_candidates if v['origin'] == current_vfv['origin']]
                if connectivity_mode == 'disconnect' or (connectivity_mode == 'mixed' and len(same_voxel) > 0):
                    current_vfv = same_voxel[0]
                else:
                    current_vfv = next_candidates[0]
            else:
                current_vfv = next_candidates[0]
                
            cycle_points.append(current_vfv['juncture'])
            visited_junctures.add(tuple(current_vfv['juncture']))
            
            if current_vfv['juncture'] == cycle_points[0]:
                break

        cycles.append(cycle_points)

    # Step 8 & 9: Displace & Decompose
    for cycle in cycles:
        if len(cycle) == 3:
            triangles.append(cycle)
        else:
            if resolution_mode == 'L':
                v0 = cycle[0]
                for i in range(1, len(cycle) - 1):
                    triangles.append([v0, cycle[i], cycle[i+1]])
            else:
                avg = np.mean(cycle, axis=0)
                for i in range(len(cycle)):
                    triangles.append([avg, cycle[i], cycle[(i+1)%len(cycle)]])

    # Step 10: Filter unphysical triangles
    valid_triangles = []
    for tri in triangles:
        if all(np.all(p >= 0) for p in tri):
            valid_triangles.append(tri)
            
    return valid_triangles
```

## Subtopics

### [STEVE Hypersurface Generation](9503-steve-hypersurface-generation.md)
STEVE (Space-Time-Enclosing Volume Extraction) is an algorithm for extracting iso-valued hypersurfaces from 4D data sets, guaranteeing that the resulting hypersurface is free from accidental rifts and fully encloses a region in 4D space. It generates simplex-based manifolds of codimension 1, consisting purely of 3-simplices (tetrahedrons) embedded in 4D space. Unlike methods that extrude 4D data to 5D, STEVE works directly in 4D. It builds on the VESTA framework, using a similar flowchart for mesh features, data segmentation, and ambiguity handling, but extends the vector path logic to four dimensions.

### DICONEX
DICONEX is a 2D algorithm for constructing gap-free contours from binary image data by connecting initial contour vectors (ICVs) into closed cycles, serving as the 2D analog for VESTA [S1, unofficial]. It collects oriented pixel edges separating active from inactive pixels, connects them at junctures, and treats points of ambiguity (POAs) where a single active pixel contacts another via a single point specially to avoid gaps [S1, unofficial]. At a POA, it performs a left turn for 'disconnect' mode or a right turn for 'connect' mode [S1, unofficial]. Finally, it displaces the origins of the ICVs to the middle points of their corresponding pixel edges to form the final contours [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Original VESTA:** Processes the entire dataset at once, requiring large memory to store all cycles and support points [S1, unofficial].
*   **Marching VESTA:** Memory efficient as it processes $2 \times 2 \times 2$ neighborhoods locally [S1, unofficial].

**Measured Performance:**
*   On 33 images (241x81 pixels, 8,000 active voxels): VESTA produced 6,406 triangles in ~0.124s, generating fewer support points than Extended MCA (19,218 points) which took 0.096s [S1, unofficial].
*   On 200 x-ray microtomography images (256x256 pixels, 512,603 active voxels, isovalue 135): Original VESTA L took 5.34s, Mixed L took 4.62s, while MCA L took 4.71s. VESTA generated significantly fewer points (932,739) compared to MCA (5,566,998) for the same number of triangles (1,855,666) [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Guarantees hole-free, non-degenerate, volume-enclosing surfaces. No self-intersections. Does not require template sets. Minimizes redundant support points compared to MCA [S1, unofficial].
*   **Limitations:** Does not connect voxels sharing only a single corner point (weak connectivity) by default. Requires careful handling of POAs. High-resolution mode increases vertex count [S1, unofficial].

**When to Use:**
*   When topological correctness (no holes) is critical and repair steps are undesirable [S1, unofficial].
*   When memory allows for global processing (Original VESTA) or when a marching variant is preferred for large datasets [S1, unofficial].

**When Not to Use:**
*   When corner connectivity is required without custom template insertion [S1, unofficial].

## Background
VESTA was introduced as a novel volume-enclosing surface extraction technique for 3D data sets on cubic lattices [S1, unofficial]. It was developed to address the limitations of the Marching Cubes Algorithm (MCA), particularly the generation of holes and the need for extensive template sets to resolve ambiguities [S1, unofficial]. The method is analogous to the 2D DICONEX algorithm [S1, unofficial]. It allows for six different surface types based on connectivity (disconnect/connect/mixed) and resolution (L/H) modes [S1, unofficial].

## Sources
[S1] Volume-Enclosing Surface Extraction, https://arxiv.org/abs/1011.1787v4, fetched 2026-10-26 (unofficial)
[S2] STEVE - Space-Time-Enclosing Volume Extraction, https://arxiv.org/abs/1302.5683, fetched 2026-10-27 (unofficial)
