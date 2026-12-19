# Plane Slicing

Also called: Multi-axis Slicing, Plane Slicing with Marching Cubes, Slice Plane Rendering

## Overview
Plane Slicing is a volume rendering method that approximates a 3D scalar field by slicing volumetric cells into polygons on evenly spaced planes perpendicular to the X, Y, and Z axes, then rendering these polygons using graphics hardware [S1, S2][S3, unofficial]. It solves the problem of rendering unstructured or curvilinear grids on standard rasterization pipelines by converting complex cell geometries into a set of planar primitives [S1, S2]. It differs from its parent [Slice Geometry Generation](6883-slice-geometry-generation.md) by specifically generating geometry on a fixed, regular grid of axes rather than arbitrary cut-planes, and from [MC Slicing](15782-mc-slicing.md) by relying on pre-computed axis-aligned slices rather than dynamic isosurface extraction [S1, S2][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset (structured or unstructured grid) with scalar values at cell vertices; a transfer function mapping scalar values to color and opacity.
*   **Output:** A 2D image rendered via back-to-front alpha blending.

**Data Structures:**
The method generates three sets of polygon arrays, one for each axis (X, Y, Z).
*   **Slice Array:** A list of polygons (triangles or quads) for a specific slice plane.
*   **Vertex Attributes:** Each polygon vertex stores its 3D position and its normalized scalar value.
*   **Transfer Function:** Stored as a 1D texture map, where the scalar value serves as the texture coordinate [S1, S2][S3, unofficial].

**Parameters:**
*   **Slice Density:** Several hundred evenly spaced slicing planes per axis (X, Y, Z) [S1, S2].
*   **Threshold:** A volume threshold below which cells are not sliced but handled by anti-aliasing splats [S1, S2].

**Steps:**

1.  **Preprocessing (Slicing):**
    *   Generate several hundred evenly spaced planes perpendicular to the X, Y, and Z axes [S1, S2].
    *   For each cell in the volume, incrementally slice it into polygons using these planes [S1, S2].
    *   Use a variant of the Marching Cubes algorithm to determine the intersection of the cell with the planes [S1, S2][S3, unofficial].
    *   Group the resulting polygons for each slice into an array for efficient rendering [S1, S2].
    *   *Note:* Cells below a specific volume threshold are excluded from this slicing process [S1, S2].

2.  **Transfer Function Setup:**
    *   Normalize the scalar values of the polygon vertices to the range [0, 1] [S1, S2][S3, unofficial].
    *   Store the transfer function in a 1D texture map [S1, S2][S3, unofficial].
    *   Adjust the texture map to account for alpha dithering, ensuring that low per-slice opacities (required due to high slice density) remain visible on hardware with limited bit-depth (e.g., 8 bits per channel) [S1, S2][S3, unofficial].

3.  **Rendering Selection:**
    *   Determine the viewing direction.
    *   Select the set of slices (X, Y, or Z) whose axis is closest to the viewing direction [S1, S2][S3, unofficial].

4.  **Rendering:**
    *   Sort the selected slices from back to front relative to the camera [S1, S2][S3, unofficial].
    *   Render the polygons using graphics hardware with opacity blending (alpha blending) [S1, S2][S3, unofficial].
    *   Use the normalized scalar value of each vertex as a 1D texture coordinate to fetch color and opacity from the transfer function texture [S1, S2][S3, unofficial][S4].

5.  **Anti-Aliasing (Optional/Supplementary):**
    *   For cells that were skipped during slicing (below threshold) or small cells missed between slice planes, render anti-aliased ellipsoidal splats [S1, S2][S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plane_slicing_render(volume_data, transfer_function_texture, view_direction):
    # 1. Preprocessing: Generate slices
    # Generate several hundred evenly spaced planes for X, Y, Z axes
    planes_x = generate_evenly_spaced_planes(axis='X', count=several_hundred)
    planes_y = generate_evenly_spaced_planes(axis='Y', count=several_hundred)
    planes_z = generate_evenly_spaced_planes(axis='Z', count=several_hundred)
    
    # Slice cells into polygons using Marching Cubes variant
    # Only slice cells above a specific volume threshold
    slices_x = []
    slices_y = []
    slices_z = []
    
    for cell in volume_data.cells:
        if cell.scalar_value < volume_threshold:
            continue # Skip low-value cells for slicing
            
        # Slice cell against X planes
        polys_x = slice_cell_with_planes(cell, planes_x, marching_cubes_variant)
        slices_x.append(polys_x)
        
        # Slice cell against Y planes
        polys_y = slice_cell_with_planes(cell, planes_y, marching_cubes_variant)
        slices_y.append(polys_y)
        
        # Slice cell against Z planes
        polys_z = slice_cell_with_planes(cell, planes_z, marching_cubes_variant)
        slices_z.append(polys_z)

    # 2. Setup Transfer Function
    # Normalize vertex scalar values to [0, 1] for texture coordinates
    # Adjust texture map for alpha dithering to handle low per-slice opacity
    transfer_function_texture.adjust_for_alpha_dithering(slice_spacing)

    # 3. Select Slices
    # Choose the axis closest to the viewing direction
    if dot(view_direction, vector(1,0,0)) > dot(view_direction, vector(0,1,0)) and \
       dot(view_direction, vector(1,0,0)) > dot(view_direction, vector(0,0,1)):
        selected_slices = slices_x
        axis = 'X'
    elif dot(view_direction, vector(0,1,0)) > dot(view_direction, vector(0,0,1)):
        selected_slices = slices_y
        axis = 'Y'
    else:
        selected_slices = slices_z
        axis = 'Z'

    # 4. Render
    # Sort slices back-to-front relative to camera
    sorted_slices = sort_slices_back_to_front(selected_slices, camera_position)
    
    for slice in sorted_slices:
        for polygon in slice.polygons:
            # Render polygon with alpha blending
            # Use normalized scalar value as 1D texture coordinate
            render_polygon(polygon, transfer_function_texture, blend_mode='alpha')

    # 5. Anti-Aliasing for missed/small cells
    # Render ellipsoidal splats for cells below threshold or missed by planes
    for cell in volume_data.cells:
        if cell.scalar_value < volume_threshold:
            render_ellipsoidal_splat(cell, transfer_function_texture)
```

**Edge Cases and Pitfalls:**
*   **Small Cells:** Small cells may fall between slice planes or have no pixel centers inside their slice polygons, causing them to be missed during scan conversion [S1, S2][S3, unofficial]. This is mitigated by rendering anti-aliased ellipsoidal splats for these cells [S1, S2][S3, unofficial].
*   **Low Opacity:** As slice density increases, per-slice opacity must be reduced to maintain transparency. This can result in opacities too small to register on 8-bit hardware [S1, S2][S3, unofficial]. Alpha dithering is required to expand the range of allowable opacity values [S1, S2][S3, unofficial].
*   **Perspective View:** In perspective views, viewing rays between slanted slice planes vary in length, potentially requiring per-pixel opacity corrections [S1, S2].

## Subtopics

### [View-Oriented Planes Technique](1781-view-oriented-planes-technique.md)
The View-Oriented Planes Technique is a volume rendering method that covers the entire data volume with a fixed number of oriented planes. It differs from its parent [Plane Slicing](845-plane-slicing.md) by using view-oriented planes instead of axis-aligned ones, and from [MC Slicing](15782-mc-slicing.md) by relying on a fixed plane count rather than isosurface extraction.

### [Plane Composing Algorithms](2154-plane-composing-algorithms.md)
Plane Composing Algorithms are a category of direct volume rendering methods that operate by dividing a volumetric model into a series of slices (planes) and compositing them to produce the final image. They differ from image-order methods like Ray Casting by compositing pre-generated slices rather than intersecting rays per pixel. This family is most effective when the view plane is fixed parallel to the volume edges, allowing efficient voxel access as planar slices.

### [Slice Plane Ordering](4041-slice-plane-ordering.md)
Slice Plane Ordering is a rendering rule for object-order volume rendering that dictates the draw order of geometric slices to ensure correct alpha blending of transparent data. It solves the problem of visual artifacts where transparent objects appear blended in front of obscured objects when rendered in arbitrary order. Unlike view-oriented techniques that adapt slice geometry to the camera, this method relies on sorting pre-generated planar slices along the viewing axis.

### [MC Slicing](15782-mc-slicing.md)
MC Slicing is a volume rendering method that applies the pre-calculated table look-up idea from the Marching Cubes algorithm to efficiently triangulate the intersection of a slicing plane with a hexahedron (volume). It solves the problem of generating polygon geometry for view-aligned slices by reducing the number of intersection calculations per slice compared to standard convex hull approaches. It sets itself apart from its siblings, [Plane Composing Algorithms](2154-plane-composing-algorithms.md) and [Slice Plane Ordering](4041-slice-plane-ordering.md), by leveraging the 256-case vertex classification of Marching Cubes to determine intersected edges and their ordering in linear time, rather than computing intersections for all 12 edges of the hexahedron.

### Multi-Directional Slicing
Multi-Directional Slicing is a slicing-based approach to render unstructured data by generating slices perpendicular to the X, Y, and Z axes for each cell [S4]. The camera view determines which of the three slices (X, Y, or Z) is used [S4]. The value of each sample is computed by interpolating the cell vertices, and each corresponding scalar value is used as a 1D texture coordinate to obtain the color [S4]. Slices are rendered depending on their distance from the viewing direction in a back-to-front order, and colors are blended to generate the final pixel color [S4].

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(N \cdot P)$, where $N$ is the number of cells and $P$ is the number of planes per axis [S1, S2]. Rendering is $O(M)$, where $M$ is the number of generated polygons, plus sorting overhead [S1, S2].
*   **Memory Complexity:** Requires storage for three sets of polygon arrays (X, Y, Z) [S1, S2].
*   **Measured Performance:** Uses "several hundred" evenly spaced planes per axis [S1, S2].
*   **Strengths:** Efficient OpenGL rendering due to pre-grouped polygons; supports progressive refinement; handles unstructured grids [S1, S2][S3, unofficial].
*   **Limitations:** Requires significant preprocessing; may miss small cells between planes; perspective view requires opacity corrections [S1, S2][S3, unofficial].
*   **When to use:** When rendering unstructured or curvilinear grids on rasterization hardware with interactive requirements [S1, S2][S3, unofficial].
*   **When not to use:** When high precision is required for small features between planes without splatting; when view direction changes frequently requiring regeneration of slices [S1, S2].

## Background
Plane Slicing was proposed by Max et al. as a method for volume rendering of curvilinear and unstructured grids [S1, S2][S3, unofficial][S4]. It builds on earlier work by Yagel et al. [S1, S2]. The method was developed to allow efficient rendering of complex volumetric data on graphics hardware by converting cell geometries into planar polygons [S1, S2]. It is used in scientific visualization for interactive exploration of large datasets [S1, S2][S3, unofficial].

## Sources
[S1] Volume rendering for curvilinear and unstructured grids, https://doi.org/10.1109/cgi.2003.1214468, fetched 2026-10-24
[S2] Volume Rendering for Curvilinear and Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/cgi2003.pdf, fetched 2026-10-27
[S3] Volume rendering for curvilinear and unstructured grids, https://www.researchgate.net/publication/4023713_Volume_rendering_for_curvilinear_and_unstructured_grids, fetched 2026-10-30 (unofficial)
[S4] A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data, https://doi.org/10.1109/tvcg.2018.2833113, fetched 2026-10-24
