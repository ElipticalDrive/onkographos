# 3D reconstruction based on edge growth

## Overview
3D reconstruction based on edge growth is a region-growing iso-surface extraction technique that propagates from seed triangles through a queue of growth edges [S1]. It explicitly tracks iso-surface connectivity across cube boundaries by classifying growth edges into triangle and quadrangle types, applying 17 specific topological configurations to extract connected iso-surface triangles [S1].

## How it works
**Inputs:** A 3D scalar field (volume data), an iso-surface threshold $Y$, and one or more seed triangles (manually selected or from a designated 3D area) [S1].
**Outputs:** A set of iso-surface triangles forming the reconstructed mesh [S1].

### Data Structures
*   **Cube Grid:** The volume is discretized into cubes. Each cube maintains two integer markers: `Processing Marker` (records how the cube was processed) and `Growth Marker` (records how the cube's growth information is put into the growth queue) [S1].
*   **Growth Queue:** Stores pending growth edge information, including edge type, endpoints, and associated cube index [S1].
*   **Growth Edge Types:** Triangle edges (endpoints on adjacent edges, forming a triangle) and quadrangle edges (endpoints on opposite sides, dividing the cube into two quadrangles) [S1].

### Interpolation
The algorithm uses a three-segment interpolation method, which lies between linear interpolation and midpoint selection [S1]. For an edge with endpoints $p_1, p_2$ having gray values $hu_1, hu_2$, and iso-surface threshold $Y$, the intersection point coordinates are calculated such that the intersection lies strictly between the two endpoints on that side [S1].

### Vertex Naming Conventions
To resolve topological configurations, vertices are named relative to the growth edge endpoints $I$ and $II$, and the surface containing the growth edge ($SS$) [S1]. The surface opposite to $SS$ is named $S\_S$ [S1].
*   **Triangle Edge Naming:** The vertex on $SS$ that forms a triangle with the growth edge is named $SS$ [S1]. The vertices on $SS$ adjacent to $SS$ are named $SS\_I$ and $SS\_II$ [S1]. The vertex on $SS$ diagonal to $SS$ is named $SS\_I\_II$ [S1]. Vertices on $S\_S$ share the same suffix as their adjacent counterparts on $SS$ [S1].
*   **Quadrangle Edge Naming:** On $SS$, the vertex adjacent to $I$ that meets the threshold requirement is named $SS\_I$, while the adjacent vertex that does not meet the requirement is named $SS\_UP\_I$ [S1]. The vertex adjacent to $II$ that meets the requirement is named $SS\_II$, while the adjacent vertex that does not meet the requirement is named $SS\_UP\_II$ [S1]. Vertices on $S\_S$ share the same suffix as their adjacent counterparts on $SS$ [S1].

### Topological Configurations
The algorithm defines 17 specific topological configurations to handle the extraction of iso-surface triangles connected to the growth edge [S1].
*   **Triangle Edge Configurations (11 types):** Select a reference point $SS$. Compare its gray value $hu_{SS}$ with threshold $Y$ [S1]. If $hu_{SS} > Y$, vertices with $hu > Y$ "meet requirements" (large dots); others do not (small dots) [S1]. If $hu_{SS} \le Y$, vertices with $hu \le Y$ "meet requirements"; others do not [S1]. Based on the pattern of meeting/non-meeting vertices, one of 11 configurations is selected to extract the connected triangles [S1].
*   **Quadrangle Edge Configurations (6 types):** Compare all 8 cube vertices with threshold $Y$ [S1]. Divide vertices into "meeting requirements" and "not meeting requirements" [S1]. Select the smaller set (size 1 to 4) as the reference set [S1]. Apply the naming convention defined above [S1]. Based on the pattern, one of 6 configurations is selected to extract the iso-surface [S1].

### Cube Markers and Growth Logic
Each cube has two markers with levels 0–4 [S1]. Level 0 indicates the cube has not been processed [S1]. Level 4 indicates the cube has been processed and no further processing is required [S1]. Levels 1–3 indicate the cube has been processed but may still need processing [S1].
*   **Marker Assignment Rules:**
    1.  After extracting the seed triangle, set both markers of the corresponding cube to 4 [S1].
    2.  When growth edge information is added to the growth queue, increment the cube's `Growth Marker` by 1 [S1].
    3.  After processing a cube, set the `Processing Marker` based on the topological configuration used [S1]:
        *   Set to **4** if configuration is: 4, 5, 7, 8, 10, 11, 13, 15, or 17 [S1].
        *   Set to **3** if configuration is: 2, 3, 6, 9, 12, 14, or 16 [S1].
        *   Increment by **1** if configuration is: 1 [S1].
*   **New Growth Edge Detection:** After interpolation, determine if the intersection of the iso-surface and the cube surface forms a new growth edge [S1]. It is a new growth edge if the edge's processing label and the growth label of adjacent cubes sharing the side are both not 4 [S1].
*   **Processing Constraints:**
    *   If `Processing Marker` is 4, skip further processing of the cube [S1].
    *   If `Growth Marker` is 4, do not add growth information to the growth queue [S1].
    *   If `Processing Marker` is >1 and <4, only extract iso-surface for topological configuration 1 [S1].

### Algorithm Steps
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edge_growth_reconstruction(volume, threshold_Y, seed_triangles):
    # Initialize cube grid with Processing Marker = 0 and Growth Marker = 0
    grid = initialize_cube_grid(volume)
    growth_queue = []
    
    # Seed initialization
    for seed in seed_triangles:
        cube = get_cube_containing(seed)
        extract_iso_surface(seed, cube, threshold_Y)
        cube.processing_marker = 4
        cube.growth_marker = 4
        
    while growth_queue:
        edge_type, endpoint_I, endpoint_II, cube_idx = growth_queue.pop(0)
        cube = grid[cube_idx]
        
        # Skip if fully processed or growth limit reached
        if cube.processing_marker == 4 or cube.growth_marker == 4:
            continue
            
        # Determine configuration and extract triangles
        if edge_type == 'triangle':
            config = determine_triangle_config(cube, endpoint_I, endpoint_II, threshold_Y)
        else:
            config = determine_quadrangle_config(cube, endpoint_I, endpoint_II, threshold_Y)
            
        triangles = extract_triangles_for_config(config, cube, threshold_Y)
        
        # Update processing marker
        if config in [4, 5, 7, 8, 10, 11, 13, 15, 17]:
            cube.processing_marker = 4
        elif config in [2, 3, 6, 9, 12, 14, 16]:
            cube.processing_marker = 3
        elif config == 1:
            cube.processing_marker += 1
            
        # Check adjacent faces for new growth edges
        for face in cube.faces:
            if is_new_growth_edge(face, cube, threshold_Y):
                growth_queue.append(('triangle', face.endpoint1, face.endpoint2, cube_idx))
                cube.growth_marker += 1
                
    return all_extracted_triangles
```

## Subtopics

### Alligator
Alligator is an algorithm by Kalvin et al. that constructs a Boundary Representation (B-rep) by examining the image slice by slice [S2, unofficial]. It takes a binary volumetric image as input and constructs the B-rep by successive additions of surface pieces [S2, unofficial]. The algorithm uses classical B-rep operations, such as adding new surface pieces, to guarantee topological consistency of the result [S2, unofficial]. Decimation of coplanar facets is implicit in this representation [S2, unofficial]. The structure manipulated during extraction is more expensive in memory and computation time than simple triangulated surfaces [S2, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Explicitly tracks iso-surface connectivity across cube boundaries and extracts only triangles connected to the current growth front [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method is described in a paper titled "A marching cube algorithm based on edge growth" [S1].

## Sources
[S1] A marching cube algorithm based on edge growth, https://doi.org/10.1016/j.vrih.2021.08.006, fetched 2026-10-26
[S2] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
