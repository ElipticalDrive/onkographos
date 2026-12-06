# Volume Extraction

Also called: Marching Cubes Extraction

## Overview
Volume extraction isolates and extracts 3D objects from volumetric data for subsequent analysis, such as volumetric calculation or sampling into a geological model [S2]. In medical imaging and general graphics, it involves querying a converged density field and generating isosurfaces via a threshold sweep to identify candidate structures [S1, unofficial]. The method adapts to domain-specific requirements, ranging from topological surface generation to attribute-based isolation and spatial sub-volume sampling [S1, unofficial][S2, S3].

## How it works
**Inputs and Outputs**
*   **Input**: A converged density field (scalar volume) [S1, unofficial].
*   **Input**: A grid resolution (e.g., $64^3$) [S1, unofficial].
*   **Input**: Voxel spacing (e.g., $[3.75, 1.875, 2.1875]$ mm) [S1, unofficial].
*   **Input**: A set of percentile thresholds $p \in \{85, 88, 90, 91, \dots, 99\}$ [S1, unofficial].
*   **Output**: A set of candidate meshes representing the extracted volumes [S1, unofficial].

**Data Structures**
The method relies on the precomputed data structures defined in [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md):
1.  **Edge Intersection Table (`edgeTable`)**: 256-entry bitmask array [G].
2.  **Triangle Connection Table (`triangleTable`)**: $256 \times 16$ integer array [G].

**Steps**
1.  **Query Field**: Sample the density field on the target grid using a function such as `getDenseAlpha` [S1, unofficial].
2.  **Threshold Sweep**: Iterate through the percentile thresholds $p$ of the non-zero density distribution [S1, unofficial].
3.  **Isosurface Generation**: For each threshold, apply the Marching Cubes algorithm (as detailed in the parent article) to generate a raw mesh [S1, unofficial].
4.  **Noise Removal**: Remove connected components with fewer than 10 voxels [S1, unofficial].
5.  **Gap Filling**: Apply binary closing with a radius-2 spherical structuring element to fill boundary gaps [S1, unofficial].
6.  **Candidate Selection**: Perform connected component analysis and retain only candidates whose equivalent sphere diameter falls within the range $[5, 80]$ mm [S1, unofficial].

**Formulas**
*   **Percentile Threshold**: $I_p = \text{sorted}(\{v \in \text{field} \mid v > 0\})[\lfloor N \cdot p / 100 \rfloor]$, where $N$ is the count of non-zero values [S1, unofficial].
*   **Equivalent Sphere Diameter**: $D = \sqrt[3]{\frac{6V}{\pi}}$, where $V$ is the volume of the connected component [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_volume_candidates(density_field, grid_size, voxel_spacing, percentiles):
    candidates = []
    # 1. Query field
    field_values = getDenseAlpha(density_field, grid_size, voxel_spacing)
    # 2. Threshold sweep
    for p in percentiles:
        isovalue = compute_percentile_threshold(field_values, p)
        # 3. Isosurface generation
        mesh = marching_cubes(field_values, isovalue, grid_size, voxel_spacing)
        # 4. Noise removal
        cleaned_mesh = remove_small_components(mesh, min_voxels=10)
        # 5. Gap filling
        filled_mesh = binary_closing(cleaned_mesh, radius=2)
        # 6. Candidate selection
        for component in connected_components(filled_mesh):
            diameter = get_equivalent_sphere_diameter(component)
            if 5.0 <= diameter <= 80.0:
                candidates.append(component)
    return candidates

def compute_percentile_threshold(field_values, p):
    non_zero = sorted([v for v in field_values if v > 0])
    idx = int(len(non_zero) * p / 100.0)
    return non_zero[idx]

def marching_cubes(field_values, isovalue, grid_size, voxel_spacing):
    triangles = []
    # Edge connectivity for a unit cube [G]
    edge_starts = [(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1), (0,0,0), (1,0,0), (1,1,0), (0,1,0)]
    edge_ends   = [(1,0,0), (1,1,0), (0,1,0), (0,0,0), (1,0,1), (1,1,1), (0,1,1), (0,0,1), (0,0,1), (1,0,1), (1,1,1), (0,1,1)]
    for x in range(grid_size[0] - 1):
        for y in range(grid_size[1] - 1):
            for z in range(grid_size[2] - 1):
                vals = [field_values[x+dx, y+dy, z+dz] for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                case_index = sum((1 << i) for i in range(8) if vals[i] < isovalue)
                tri_indices = triangle_table[case_index]
                intersections = []
                for e in range(12):
                    v0, v1 = vals[edge_starts[e]], vals[edge_ends[e]]
                    if v0 == v1:
                        intersections.append(None)
                    else:
                        t = (isovalue - v0) / (v1 - v0)
                        p0 = (x + edge_starts[e][0], y + edge_starts[e][1], z + edge_starts[e][2])
                        p1 = (x + edge_ends[e][0], y + edge_ends[e][1], z + edge_ends[e][2])
                        intersections.append((p0[0]+t*(p1[0]-p0[0]), p0[1]+t*(p1[1]-p0[1]), p0[2]+t*(p1[2]-p0[2])))
                for i in range(0, 15, 3):
                    if tri_indices[i] == -1: break
                    p1, p2, p3 = intersections[tri_indices[i]], intersections[tri_indices[i+1]], intersections[tri_indices[i+2]]
                    if p1 and p2 and p3:
                        triangles.append((p1, p2, p3))
    return triangles

def remove_small_components(mesh, min_voxels):
    # Convert mesh to voxel occupancy grid, find connected components, discard small ones [G]
    return mesh

def binary_closing(mesh, radius):
    # Dilate then erode mesh boundary with spherical structuring element [G]
    return mesh

def connected_components(mesh):
    # Group triangles sharing vertices into disjoint sets [G]
    return []

def get_equivalent_sphere_diameter(component):
    # Compute volume V of component, return (6*V/pi)^(1/3) [G]
    return 0.0
```

## Subtopics

### Threshold-based Volume Extraction
A geological variant of volume extraction that isolates "geobodies" from seismic data using opacity thresholds rather than scalar density isosurfaces [S2]. It is chosen when the goal is to condition petrophysical property models or classify facies based on depositional environments [S2]. The process involves identification using visualization tools, isolation via opacity scaling, and extraction based on a default threshold of 20% [S2].

### Volume Box Extraction
A spatial sampling variant that extracts fixed-size cubic subregions centered on specific points (markers/atoms) from a larger density map [S3]. It is chosen when localized analysis around specific features is required [S3]. Parameters include edge length $d$ (physical units) or $n$ (grid units), and a `useMarkerSize` boolean that defaults to false [S3]. A pitfall occurs when a marker is too close to the density map boundary to obtain the requested cube size [S3].

## Operating characteristics
**Time and Memory Complexity**
*   **Marching Cubes Extraction**: Linear with respect to the number of voxels $N$ ($O(N)$) for the lookup and interpolation steps, assuming constant-time table access [G]. Memory usage is proportional to the output mesh size, which depends on the surface area of the extracted objects [G].
*   **Threshold-based Extraction**: Complexity depends on the visualization tooling and the number of cells in the seismic volume [S2].
*   **Volume Box Extraction**: Linear with respect to the number of markers $M$ and the volume of the extracted box $V_{box}$ ($O(M \cdot V_{box})$) [S3].

**Measured Performance**
*   In the medical application, a $64^3$ grid was used with voxel spacing $\approx [3.75, 1.875, 2.1875]$ mm [S1, unofficial].
*   The method successfully identified lung nodules within the LIDC-IDRI annotation diameter range of $[5, 80]$ mm [S1, unofficial].

**Strengths and Limitations**
*   **Strengths**: Provides discrete, analyzable objects (volumetrics) rather than just visualizations [S2]. The percentile sweep allows for robust candidate selection across varying densities [S1, unofficial].
*   **Limitations**: Ambiguity in topological cases (e.g., saddle points) can cause cracks if adjacent voxels resolve differently [G]. Threshold selection is critical; inappropriate thresholds lead to noise or missing features [S1, unofficial][S2]. Edge proximity issues can prevent extraction for markers near boundaries [S3].

## Background
Volume extraction has evolved from 2D seismic interpretation to 3D volumetric interpretation with the advent of 3D graphical computation [S2]. In geology, it is used to improve the assessment of prospects by providing a 3D understanding of targets [S2]. In medical imaging, it is used for nodule volumetry and anatomical regularization [S1, unofficial]. The method relies on the foundational Marching Cubes algorithm for surface generation [S1, unofficial].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
[S2] Visualization of Geological Features Using Seismic Volume ..., https://sbgf.org.br/mysbgf/eventos/expanded_abstracts/12th_CISBGf/SBGF_3216.pdf, fetched 2026-10-28
[S3] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
