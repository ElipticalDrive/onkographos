# Plane Slicing

Also called: Multi-axis Slicing, Plane Slicing with Marching Cubes, Slice Plane Rendering

## Overview
Plane Slicing is a volume rendering method that approximates a 3D scalar field by slicing volumetric cells into polygons on evenly spaced planes perpendicular to the X, Y, and Z axes, then rendering these polygons using graphics hardware [S1, S2][S3, unofficial]. It solves the problem of rendering unstructured or curvilinear grids on standard rasterization pipelines by converting complex cell geometries into a set of planar primitives [S1, S2]. It differs from its parent [Slice Geometry Generation](6883-slice-geometry-generation.md) by generating geometry on a fixed, regular grid of axes perpendicular to X, Y, and Z [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset (structured or unstructured grid) with scalar values at cell vertices; a transfer function mapping scalar values to color and opacity [S1, S2][S3, unofficial].
*   **Output:** A 2D image rendered via back-to-front alpha blending [G].

**Data Structures:**
The method generates three sets of polygon arrays, one for each axis (X, Y, Z) [S1, S2].
*   **Slice Array:** A list of polygons (triangles or quads) for a specific slice plane [S1, S2].
*   **Vertex Attributes:** Each polygon vertex stores its 3D position and its normalized scalar value [S1, S2].
*   **Transfer Function:** Stored as a 1D texture map, where the scalar value serves as the texture coordinate [S1, S2][S3, unofficial].

**Parameters:**
*   **Slice Density:** Several hundred evenly spaced slicing planes per axis (X, Y, Z) [S1, S2].
*   **Threshold:** A volume threshold below which cells are not sliced but handled by anti-aliasing splats [S1, S2].

**Steps:**

1.  **Preprocessing (Slicing):**
    *   Generate several hundred evenly spaced planes perpendicular to the X, Y, and Z axes [S1, S2].
    *   For each cell in the volume, incrementally slice it into polygons using these planes [S1, S2].
    *   Use a variant of the Marching Cubes algorithm to slice the cells [S1, S2][S3, unofficial].
    *   Group the resulting polygons for each slice into an array for efficient rendering [S1, S2].
    *   Cells below a specific volume threshold are excluded from this slicing process [S1, S2].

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

```python
def plane_slicing(volume_data, transfer_function, view_direction, num_planes=300, threshold=0.0):
    # 1. Preprocessing: Generate evenly spaced planes for X, Y, Z axes
    spacing = 1.0 / num_planes
    planes_x = [i * spacing for i in range(num_planes)]
    planes_y = [i * spacing for i in range(num_planes)]
    planes_z = [i * spacing for i in range(num_planes)]

    slices_x, slices_y, slices_z = [], [], []

    # Compute global scalar range for normalization
    min_scalar = min(cell.scalar_value for cell in volume_data.cells)
    max_scalar = max(cell.scalar_value for cell in volume_data.cells)

    for cell in volume_data.cells:
        # Skip cells below threshold; they are handled by splats instead [S1, S2]
        if cell.scalar_value < threshold:
            continue

        # Slice cell against planes using a Marching Cubes variant [S1, S2]
        # Note: The exact intersection algorithm for the MC variant is not detailed in the sources [G]
        polys_x = [] # Placeholder for MC variant slicing logic [G]
        polys_y = [] # Placeholder for MC variant slicing logic [G]
        polys_z = [] # Placeholder for MC variant slicing logic [G]

        slices_x.append(polys_x)
        slices_y.append(polys_y)
        slices_z.append(polys_z)

    # 2. Transfer Function Setup
    # Normalize vertex scalar values to [0, 1] for 1D texture coordinates [S1, S2]
    for axis_slices in [slices_x, slices_y, slices_z]:
        for polys in axis_slices:
            for poly in polys:
                for vertex in poly.vertices:
                    vertex.tex_coord = (vertex.scalar_value - min_scalar) / (max_scalar - min_scalar)

    # Adjust texture map for alpha dithering to handle low per-slice opacity on 8-bit hardware [S1, S2]
    transfer_function.apply_alpha_dithering(num_planes)

    # 3. Rendering Selection
    # Select the axis closest to the viewing direction [S1, S2]
    axis_x_dot = abs(dot(view_direction, (1, 0, 0)))
    axis_y_dot = abs(dot(view_direction, (0, 1, 0)))
    axis_z_dot = abs(dot(view_direction, (0, 0, 1)))

    if axis_x_dot >= axis_y_dot and axis_x_dot >= axis_z_dot:
        selected_slices = slices_x
    elif axis_y_dot >= axis_z_dot:
        selected_slices = slices_y
    else:
        selected_slices = slices_z

    # 4. Rendering
    # Sort slices back-to-front relative to the camera [S1, S2]
    # Note: Exact sorting metric depends on camera projection; sources specify back-to-front order [G]
    sorted_slices = sorted(selected_slices, key=lambda s: dot(s.center, view_direction))

    for slice_group in sorted_slices:
        for polygon in slice_group:
            # Render polygon with graphics hardware using opacity blending [S1, S2]
            # Use normalized scalar value as 1D texture coordinate [S1, S2][S4]
            pass # Standard graphics hardware rasterization with alpha blending [S1, S2]

    # 5. Anti-Aliasing for missed/small cells
    # Render ellipsoidal splats for cells below threshold or missed between planes [S1, S2]
    for cell in volume_data.cells:
        if cell.scalar_value < threshold:
            pass # Anti-aliased ellipsoidal splatting for small/missed cells [S1, S2]
```

**Edge Cases and Pitfalls:**
*   **Small Cells:** Small cells may fall between slice planes or have no pixel centers inside their slice polygons, causing them to be missed during scan conversion [S1, S2][S3, unofficial]. This is mitigated by rendering anti-aliased ellipsoidal splats for these cells [S1, S2][S3, unofficial].
*   **Low Opacity:** As slice density increases, per-slice opacity must be reduced to maintain transparency [S1, S2][S3, unofficial]. This can result in opacities too small to register on 8-bit hardware [S1, S2][S3, unofficial]. Alpha dithering is required to expand the range of allowable opacity values [S1, S2][S3, unofficial].
*   **Perspective View:** In perspective views, viewing rays between slanted slice planes vary in length; the authors note that per-pixel opacity corrections for this effect are a future goal [S1, S2].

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
*   **Memory Complexity:** Requires storage for three sets of polygon arrays (X, Y, Z) [S1, S2].
*   **Measured Performance:** Uses "several hundred" evenly spaced planes per axis [S1, S2].
*   **Strengths:** Efficient OpenGL rendering due to pre-grouped polygons; supports progressive refinement; handles unstructured grids [S1, S2][S3, unofficial].
*   **Limitations:** Requires significant preprocessing; may miss small cells between planes; perspective view requires opacity corrections [S1, S2][S3, unofficial].
*   **When to use:** When rendering unstructured or curvilinear grids on rasterization hardware with interactive requirements [S1, S2][S3, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Plane Slicing was proposed by Max et al. as a method for volume rendering of curvilinear and unstructured grids [S1, S2][S3, unofficial][S4]. It builds on earlier work by Yagel et al. [S1, S2]. The method was developed to allow efficient rendering of complex volumetric data on graphics hardware by converting cell geometries into planar polygons [S1, S2]. It is used in scientific visualization for interactive exploration of large datasets [S1, S2][S3, unofficial].

## Sources
[S1] Volume rendering for curvilinear and unstructured grids, https://doi.org/10.1109/cgi.2003.1214468, fetched 2026-10-24
[S2] Volume Rendering for Curvilinear and Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/cgi2003.pdf, fetched 2026-10-27
[S3] Volume rendering for curvilinear and unstructured grids, https://www.researchgate.net/publication/4023713_Volume_rendering_for_curvilinear_and_unstructured_grids, fetched 2026-10-30 (unofficial)
[S4] A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data, https://doi.org/10.1109/tvcg.2018.2833113, fetched 2026-10-24
