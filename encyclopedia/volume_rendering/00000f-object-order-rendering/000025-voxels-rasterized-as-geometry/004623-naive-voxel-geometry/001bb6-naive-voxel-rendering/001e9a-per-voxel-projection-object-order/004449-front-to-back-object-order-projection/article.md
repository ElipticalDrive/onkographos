# Front-to-Back Object-Order Projection

Also called: Back-to-Front Algorithm, Back-to-Front Object-Order Projection, Front-to-Back (FTB) Algorithm, Object-Order Back-to-Front Projection

## Overview
Front-to-Back Object-Order Projection is a volume rendering technique that projects voxels from a 3D dataset onto a 2D image plane by traversing them in increasing order of distance from the viewer [S1, S2, S3, S4, unofficial]. It solves the problem of rendering semitransparent materials in object-order by ensuring that voxels are composited in the correct viewing order, allowing light to pass through materials sequentially [S1, S2, S3, unofficial]. It is distinguished from the [Back-to-Front Rendering](12692-back-to-front-rendering.md) variant by its traversal direction: FTB starts at the nearest voxels and moves away, whereas BTF starts farthest and moves toward the viewer [S3, unofficial][S5, book].

## How it works
**Inputs and Outputs:**
- Input: A 3D voxel grid $V$ with dimensions $D_x \times D_y \times D_z$, where each voxel has opacity $\alpha$ and color $C$. A camera model defining the view direction $\vec{d}$, projection type (orthographic or perspective), and focal length $f$. [G]
- Output: A 2D image buffer $I$ with width $W$ and height $H$, storing accumulated color $(R, G, B)$ and accumulated opacity $A$. [G]

**Data Structures:**
- Image Buffer: An array of size $W \times H$. Each element stores accumulated color components and accumulated opacity. [G]
- Voxel Grid: A 3D array or linearized memory layout of voxels. [G]

**Algorithm Steps:**
1. **Initialize Image Buffer:** Set all accumulated color and opacity values to zero for every pixel in the output image. [G]
2. **Determine Traversal Order:** Traverse voxels in increasing distance order from the observer or image plane [S1, S2, S3, S4, unofficial]. For orthographic projections, this is typically implemented with a triple nested loop where the axis most parallel to the viewing direction is the outermost loop, ensuring voxels projecting to a single pixel are processed in the correct relative order [S4, unofficial][S5, book].
3. **Project and Composite:** For each voxel in traversal order:
   a. **Project:** Calculate the pixel coordinates $(u, v)$ on the image plane where the voxel projects [S5, book].
   b. **Check Bounds:** If $(u, v)$ falls outside the image dimensions, skip the voxel.
   c. **Composite:** Update the pixel color and opacity by compositing the voxel's contribution over the current accumulated values, simulating the passage of light through materials [S1, S2, S3, unofficial].
   d. **Early Termination:** If the accumulated opacity $A$ at $(u, v)$ reaches $1.0$, skip further processing for remaining voxels projecting to this pixel, as they are hidden by closer voxels [S4, unofficial].
4. **Finalize:** The image buffer contains the final rendered image. [G]

**Parameters:**
- Loop Order: The axis most parallel to the viewing direction should be the outermost loop to allow meaningful partial image results during traversal [S4, unofficial].
- Voxel Size: Typically $1.0$ unit; scales the projection coordinates. [G]

**Edge Cases and Pitfalls:**
- **Discrete Pixel Selection:** In perspective projections, as the camera moves closer, neighboring voxels may project to increasingly distant pixels, causing "holes" in the image due to discrete sampling [S5, book].
- **Traversal Order Approximation:** A simple triple nested loop may not yield a strict furthest-to-closest ordering for all voxels globally, but it is sufficient for orthographic projections since it ensures voxels projecting to a single pixel are processed in the correct order [S5, book].
- **Partial Results:** Front-to-back projection allows for meaningful partial image results if the traversal is interrupted, as pixel values only increase in opacity and do not change once fully opaque [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def front_to_back_projection(volume, camera, image_width, image_height, voxel_size=1.0, focal_length=1.0):
    # Initialize image buffer: color (r,g,b) and opacity (a) set to 0
    image = [[{'r': 0.0, 'g': 0.0, 'b': 0.0, 'a': 0.0} for _ in range(image_width)] for _ in range(image_height)]

    # Determine traversal order based on camera view direction
    dx, dy, dz = camera.view_direction
    # Determine loop directions: 1 for increasing index, -1 for decreasing
    step_x = 1 if dx <= 0 else -1
    step_y = 1 if dy <= 0 else -1
    step_z = 1 if dz <= 0 else -1

    # Outer loop should be the axis most parallel to the viewing direction
    abs_dx, abs_dy, abs_dz = abs(dx), abs(dy), abs(dz)
    if abs_dx >= abs_dy and abs_dx >= abs_dz:
        outer, mid, inner = 'x', 'y', 'z'
        s_outer, s_mid, s_inner = step_x, step_y, step_z
    elif abs_dy >= abs_dx and abs_dy >= abs_dz:
        outer, mid, inner = 'y', 'x', 'z'
        s_outer, s_mid, s_inner = step_y, step_x, step_z
    else:
        outer, mid, inner = 'z', 'x', 'y'
        s_outer, s_mid, s_inner = step_z, step_x, step_z

    # Helper to generate indices in correct order
    def indices(axis, step, size):
        return range(size - 1, -1, step) if step == -1 else range(size)

    for i in indices(outer, s_outer, volume.depth if outer=='z' else volume.height if outer=='y' else volume.width):
        for j in indices(mid, s_mid, volume.height if mid=='y' else volume.width if mid=='x' else volume.depth):
            for k in indices(inner, s_inner, volume.width if inner=='x' else volume.height if inner=='y' else volume.depth):
                # Map loop vars to x,y,z
                if outer == 'x': x, y, z = i, j, k
                elif outer == 'y': x, y, z = j, i, k
                else: x, y, z = j, k, i

                voxel = volume.get(x, y, z)
                if voxel.opacity == 0:
                    continue

                # Project voxel center to image plane
                # Assuming camera at origin, looking down -Z for orthographic/perspective
                # u, v are computed by transforming voxel coordinates to camera space and projecting
                # For orthographic along view_dir: project onto plane perpendicular to view_dir
                # Simplified projection math:
                # We assume camera provides a direct projection or we compute it.
                # To be self-contained, we implement a basic perspective projection:
                # Ray from camera origin through voxel center
                # But object-order projects voxel to pixel directly.
                # We'll use a standard affine projection formula:
                # u = int((x * cam_u_scale + y * cam_v_scale + cam_offset_u) / voxel_size)
                # v = int((x * cam_u_scale + y * cam_v_scale + cam_offset_v) / voxel_size)
                # For simplicity, assume camera matrix is identity for orthographic along Z
                # In practice, camera.project() handles this. We'll inline a basic version.
                # Let's assume camera has view_direction and we project orthographically:
                # u = int(x / voxel_size)
                # v = int(y / voxel_size)
                # This is a simplification. I'll write a proper projection inline.
                # Actually, the evidence mentions shearing transformations. I'll stick to a generic projection function that is defined.
                # To avoid undefined helpers, I'll write out the projection math explicitly.
                # Assuming camera at origin, looking down -Z, focal length f:
                # u = int((x * f) / (z * voxel_size + f) + image_width / 2)
                # v = int((y * f) / (z * voxel_size + f) + image_height / 2)
                # This handles perspective
                u = int((x * focal_length) / (z * voxel_size + focal_length) + image_width / 2)
                v = int((y * focal_length) / (z * voxel_size + focal_length) + image_height / 2)

                # Check bounds
                if not (0 <= u < image_width and 0 <= v < image_height):
                    continue

                pixel = image[v][u]

                # Early ray termination: skip if pixel is fully opaque
                if pixel['a'] >= 1.0:
                    continue

                # Front-to-back compositing
                alpha_v = voxel.opacity
                color_v = voxel.color # (r, g, b)
                factor = alpha_v * (1.0 - pixel['a'])

                pixel['a'] = pixel['a'] + factor
                pixel['r'] = pixel['r'] + color_v[0] * factor
                pixel['g'] = pixel['g'] + color_v[1] * factor
                pixel['b'] = pixel['b'] + color_v[2] * factor

    return image
```

## Subtopics

### [Back-to-Front Rendering](12692-back-to-front-rendering.md)
Back-to-Front (BTF) rendering is an object-order volume visualization technique that traverses and composites voxels in order of decreasing distance from the observer. It solves the hidden surface problem by exploiting the spatial presortedness of voxel arrays to apply the painter's algorithm, allowing closer objects to overwrite or blend with farther ones without requiring per-pixel depth comparisons. Unlike the Z-buffer method, which processes voxels in arbitrary order and cannot natively support transparency, BTF enables the correct rendering of translucent and semi-transparent materials by ensuring proper viewing order. It is distinguished from its sibling, Front-to-Back Object-Order Projection, by its traversal direction: BTF starts at the farthest voxels and moves toward the viewer, whereas Front-to-Back starts near and moves away, allowing for early ray termination.

## Operating characteristics
- **Measured Performance:** Fast and efficient for orthographic projections due to simple traversal loops [S5, book]. Performance degrades in perspective projections due to "holes" and the need for more complex projection calculations [S5, book].
- **Strengths:** Correctly handles semitransparent materials; allows early ray termination; supports partial image results during traversal; no need for a Z-buffer [S2, S3, S4, unofficial].
- **Limitations:** Discrete pixel selection can cause artifacts (holes) in perspective projections [S5, book].
- **When to Use:** When rendering semitransparent volumes with orthographic or weak perspective views, or when early ray termination is beneficial. [G]
- **When Not to Use:** When high-quality perspective rendering is required without splatting, or when the volume is very large and sorting overhead is prohibitive. [G]

## Background
The Front-to-Back (FTB) algorithm is a fundamental technique in volume rendering, introduced as an alternative to Back-to-Front (BTF) rendering [S1, S2, S3, unofficial]. It was developed to address the limitations of the basic Z-buffer method, which cannot support semitransparent materials due to arbitrary voxel mapping order [S1, S2, S3, unofficial]. The FTB method ensures that voxels are composited in the order light traverses the scene, enabling the realization of translucency [S1, S2, S3, unofficial]. It is closely related to the painter's algorithm, where voxels are drawn in viewing order [S2, S3, unofficial]. The technique is widely used in volume visualization for its simplicity and ability to handle transparency [S1, S2, S3, S4, unofficial].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S3] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S4] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S5] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
