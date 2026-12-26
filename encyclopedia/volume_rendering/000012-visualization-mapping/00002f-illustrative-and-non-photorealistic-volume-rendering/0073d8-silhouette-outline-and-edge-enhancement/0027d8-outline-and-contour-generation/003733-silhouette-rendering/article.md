# Silhouette Rendering

Also called: Disk-based silhouette rendering, Object-space line rendering, Point-based illustrative rendering of segmented data, Point-based silhouette rendering, Silhouette Rendering Pipeline, Stroke Pipeline

## Overview
Silhouette rendering is a non-photorealistic technique that enhances perceptual clarity by explicitly rendering object boundaries as stylized lines or disks [S2][S3, unofficial]. It solves the problem of ambiguous depth perception and object discrimination in complex scenes, such as medical anatomy, where distinguishing between touching or overlapping structures is critical [S1, book]. The method builds on [Outline and Contour Generation](4137-outline-and-contour-generation.md) [G] and operates in object space using either mesh lines or oriented point-based disks to generate explicit outlines that can be selectively enabled for context objects or "interesting" features [S1, book][S2][S3, unofficial].

## How it works
The method follows a pipeline of geometry data preparation, edge or point extraction, hidden line removal (HLR), and stylization [S2][S3, unofficial]. Two primary implementations exist: the object-space line rendering approach [S2] and the point-based disk rendering approach [S3, unofficial]. Both require pre-segmented volumetric data [S2][S3, unofficial].

### Inputs and Outputs
*   **Inputs:** Segmented volumetric data (binary masks or labeled regions), camera view parameters (view vector $\mathbf{v}$), and rendering style parameters (stroke width, color, opacity, disk radius) [S2][S3, unofficial].
*   **Outputs:** A 2D image where silhouettes are rendered as visible lines or overlapping disks, composited with surface or volume rendering of the underlying geometry [S2][S3, unofficial].

### Data Structures
1.  **Geometry Structure:** For line-based rendering, a structure storing mesh vertices, edges, and adjacency information is required [S2].
2.  **Surface Point Set:** For point-based rendering, a set of points $P = \{p_i\}$ extracted from the surface of segmented organs, each with a position $\mathbf{p}_i$ and normal $\mathbf{n}_i$ [S3, unofficial].
3.  **Z-Buffer:** A depth buffer storing the minimum depth of rendered surface geometry, used for HLR [S2][S3, unofficial].

### Steps

1.  **Geometry Data Preparation**
    *   **Line-based:** Create a geometry structure providing adjacency information for the segmented mesh [S2].
    *   **Point-based:** Extract an initial set of surface points from binary segmentations [S3, unofficial]. Points must be dense and uniformly cover the surface, especially near sharp edges, to ensure continuity [S3, unofficial].

2.  **Silhouette Extraction**
    *   **Line-based:** Extract significant edges, including silhouettes and feature lines, from the mesh [S2].
    *   **Point-based:** Determine the subset of points defining the silhouette by examining point normals [S3, unofficial]. A point $p_i$ is labeled a silhouette point if its normal $\mathbf{n}_i$ is almost perpendicular to the viewing direction $\mathbf{v}$ [S3, unofficial]. This is evaluated by checking if the dot product $|\mathbf{n}_i \cdot \mathbf{v}| < \epsilon$ for a small threshold $\epsilon$ [G].

3.  **Stroke/Primitive Generation**
    *   **Line-based:** Assemble extracted edges into strokes [S2].
    *   **Point-based:** Each silhouette point is associated with a disk [S3, unofficial]. The disk is oriented in 3D such that its normal is $\mathbf{n}_i$ (perpendicular to the surface) [S3, unofficial]. The radius $r$ of the disk is chosen such that disks of neighboring silhouette points overlap sufficiently to create the visual effect of a continuous pen-stroke curve [S3, unofficial].

4.  **Hidden Line Removal (HLR)**
    This step ensures that only visible parts of the silhouette are rendered [S2].
    1.  Render the underlying surface objects into the z-buffer [S2][S3, unofficial]. The frame buffer remains unchanged during this pass [S2].
    2.  For each line segment (line-based) or disk (point-based):
        *   Scan-convert the primitive [S2].
        *   Compare the primitive's z-depths against the pre-generated z-buffer [S2].
        *   Classify the primitive as hidden or visible based on local depth comparisons [S2].
        *   *Note:* In point-based rendering, disks at non-silhouette points are also rendered (scaled by a global factor) to occlude hidden silhouettes [S3, unofficial].

5.  **Stylization and Rendering**
    *   Apply stylization to visible strokes/primitives, including changing width, saturation, color, and texture [S2].
    *   Render the visible silhouette primitives [S3, unofficial]. In point-based rendering, disks at silhouette points look like thin ellipsoids because their orientation is nearly perpendicular to the view vector, producing the pen-stroke effect [S3, unofficial].
    *   **Selective Rendering:** Objects can be rendered with silhouettes enabled if they exhibit specific features (e.g., are "interesting" or touch critical structures) and without silhouettes for remaining objects [S1, book].
    *   **Ordering:** If surface rendering is used, surface objects must be rendered into the final image prior to the lines to ensure correct depth interaction [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def silhouette_rendering(segments, camera_view, style_params):
    """
    segments: List of segmented objects. Each object has 'mode' ('line' or 'point'),
              'mesh' (for line mode), 'points' (list of dicts with 'pos', 'normal' for point mode),
              and 'is_interesting' (bool for selective rendering).
    camera_view: dict with 'v' (view vector).
    style_params: dict with 'stroke_width', 'color', 'disk_radius', 'global_scale', 'silhouette_threshold'.
    """
    z_buffer = {}
    visible_primitives = []

    # Pass 1: Render surface objects into z-buffer (frame buffer unchanged) [S2][S3, unofficial]
    for obj in segments:
        # [G] Standard rasterization of surface geometry into z-buffer
        for x, y, z in obj.mesh.vertices:
            key = (int(x), int(y))
            if key not in z_buffer or z < z_buffer[key]:
                z_buffer[key] = z

    # Pass 2: Extract silhouettes and classify visibility via HLR [S2]
    for obj in segments:
        if not obj.is_interesting:
            continue

        if obj.mode == "line":
            for edge in obj.mesh.edges:
                # Scan-convert line to pixel segments [S2]
                dx, dy = edge.end.x - edge.start.x, edge.end.y - edge.start.y
                steps = max(abs(dx), abs(dy))
                for i in range(steps + 1):
                    t = i / steps if steps > 0 else 0
                    px = edge.start.x + dx * t
                    py = edge.start.y + dy * t
                    z_edge = edge.start.z + (edge.end.z - edge.start.z) * t
                    z_surf = z_buffer.get((int(px), int(py)), float('inf'))
                    if z_edge <= z_surf:
                        visible_primitives.append({'type': 'line', 'start': edge.start, 'end': edge.end, 'style': style_params})

        elif obj.mode == "point":
            silhouette_points = []
            for p in obj.points:
                if abs(dot(p.normal, camera_view.v)) < style_params.silhouette_threshold:
                    silhouette_points.append(p)

            for p in silhouette_points:
                visible_primitives.append({'type': 'disk', 'pos': p.pos, 'normal': p.normal, 'radius': style_params.disk_radius, 'style': style_params})

            for p in obj.points:
                if p not in silhouette_points:
                    visible_primitives.append({'type': 'occlusion_disk', 'pos': p.pos, 'normal': p.normal, 'radius': style_params.global_scale, 'style': style_params})

    # Pass 3: Render visible primitives to frame buffer [S3, unofficial]
    frame_buffer = []
    for prim in visible_primitives:
        # [G] Standard rasterization of line or disk to frame buffer with applied stylization
        pass
    return frame_buffer

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
```

### Parameters and Edge Cases
*   **Disk Radius:** Must be chosen to ensure overlap between neighboring silhouette points [S3, unofficial].
*   **Point Density:** Must be high enough to maintain continuity, especially at sharp edges [S3, unofficial].
*   **Pitfall:** The rendering of disks may still permit few and very small pieces of hidden silhouettes to appear [S3, unofficial]. This is generally ignored as the goal is illustrative clarity rather than photorealistic accuracy [S3, unofficial].
*   **Ordering:** If surface rendering is used, surface objects must be rendered into the final image prior to the lines to ensure correct depth interaction [S2].

## Subtopics

### [Image-space silhouette extraction with perturbation](14259-image-space-silhouette-extraction-with-perturbation.md)
Extracts silhouettes in image space using edge detection filters with optional procedural perturbation for artistic variation. Chosen for interactive frame rates with huge or animated datasets, avoiding the computational cost of object-space mesh processing.

## Operating characteristics
*   **Time Complexity:** Depends on the extraction method [S2][S3, unofficial]. Object-space line rendering requires mesh processing and HLR [S2]. Point-based rendering requires point extraction and normal calculation per point [S3, unofficial].
*   **Memory Complexity:** Requires storage for geometry/point data and a z-buffer [S2][S3, unofficial]. The stroke pipeline data is independent of the final rendering steps, allowing for efficient stylization [S2].
*   **Strengths:** Provides clear object boundaries and context [S1, book]. Allows selective highlighting of "interesting" features [S1, book]. Supports transparency and multiple shading styles [S3, unofficial].
*   **Limitations:** Requires pre-segmented data [S2][S3, unofficial]. Object-space methods can be slow for very large datasets [S2]. Point-based methods may leave small artifacts of hidden silhouettes [S3, unofficial].
*   **When to use:** Medical visualization (e.g., surgery planning) where distinguishing touching structures is critical [S1, book]. Illustrative rendering where artistic control over edges is desired [S2][S3, unofficial].
*   **When not to use:** When photorealism is the primary goal; when segmentation is not available or unreliable [S2][S3, unofficial].

## Background
Silhouette rendering originated as a technique to enhance the readability of volumetric and polygonal data in medical visualization [S1, book]. It was developed to address the difficulty users faced in interpreting complex anatomical structures, such as distinguishing lymph nodes from critical vessels in neck surgery planning [S1, book]. The object-space line rendering approach was formalized for surgery education and planning [S2]. The point-based disk rendering approach was adapted from earlier work on illustrative rendering of segmented data, enriching it with transparency and shading styles [S3, unofficial]. The technique is widely used in computer-assisted surgery and medical education software [S1, book][S2].

## Sources
[S1] Illustrative Focus+Context Approaches in Interactive Volume Visualization, https://doi.org/10.4230/dfu.sciviz.2010.136, fetched 2026-10-26 (book)
[S2] Combining Silhouettes, Surface, and Volume Rendering for Surgery Education and Planning, https://doi.org/10.2312/vissym/eurovis05/303-310, fetched 2026-10-26
[S3] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patien..., https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
