# Image-Based Volume Rendering

Also called: IBRAVR, Image-Based Volume Rendering (IBVR) with Opacity Light Fields, Opacity Light Field Rendering

## Overview
Image-Based Volume Rendering (IBVR) achieves interactive rendering of large volumetric datasets by decoupling the expensive volume integration process from the interactive viewing phase [S3, unofficial]. Instead of re-rendering the volume for every frame, IBVR precomputes a set of **Ray Slices** from multiple viewpoints and composites them into **Key Views** (opacity light fields) based on a geometric proxy surface [S3, unofficial]. This approach allows users to explore interior structures via arbitrary clipping surfaces without volumetric re-rendering, overcoming the limitations of previous methods that either lacked opacity support or restricted viewpoints to a narrow viewing cone [S3, unofficial].

## How it works
The method consists of three distinct phases: Volume Rendering (preprocessing), Key View Generation, and Interactive Viewing [S3, unofficial].

### Inputs and Outputs
*   **Inputs**: Volumetric data (rectilinear or irregular grids), a set of predefined viewpoints, and a geometric proxy surface bounding the volume [S3, unofficial].
*   **Outputs**: A set of precomputed Ray Slices, a Geometric Proxy Surface, and interactive Key Views rendered as textured quads [S3, unofficial].

### Data Structures

**Ray Slice**
A 2D RGBA image where each pixel $(u, v)$ represents a partial ray projected from a specific slice location through the volume [S3, unofficial].
*   **Fields**:
    *   $C$: Accumulated color (RGB).
    *   $\alpha$: Accumulated opacity.
*   **Layout**: Standard image format (e.g., PNG for lossless, JPEG 2000 for lossy) [S3, unofficial].
*   **Definition**: The values correspond to the volume integral along a viewing ray starting at the slice plane and extending through the remainder of the volumetric data towards the viewpoint [S3, unofficial].

**Geometric Proxy Surface**
A surface bounding the volume (e.g., bounding sphere or isosurface) used to define clipping planes [S3, unofficial]. It separates the pre-rendered interior from the interactive exterior [G].

**Key View**
A composite image generated for a specific interactive viewpoint, composed of the relevant Ray Slices and the Proxy Surface [S3, unofficial].

### Algorithm Steps

**Step 1: Volume Rendering (Preprocessing)** [S3, unofficial].
1.  Define a set of original viewpoints [S3, unofficial].
2.  For each viewpoint, generate a set of Ray Slices:
    *   Progressively move an image-aligned clipping plane through the volume back-to-front [S3, unofficial].
    *   At each slice position, clip away the volume between the clipping plane and the viewpoint [S3, unofficial].
    *   Compute the RGBA image for the remaining volume using back-to-front compositing [S3, unofficial].
    *   Store the resulting image as a Ray Slice [S3, unofficial].
    *   *Note*: The number of slices per viewpoint is adjustable and dataset-dependent (e.g., more slices for anisotropic data or to capture detail) [S3, unofficial].
3.  Define a Geometric Proxy Surface bounding the volume [S3, unofficial].

**Step 2: Key View Generation**
1.  Input: The set of Ray Slices, their associated viewpoint parameters, and the Geometric Proxy Surface [S3, unofficial].
2.  For a given interactive viewpoint:
    *   Determine which Ray Slices are visible based on the intersection of the viewing rays with the Proxy Surface [S3, unofficial].
    *   Composite the visible Ray Slices and the Proxy Surface to form the Key View [S3, unofficial].
    *   *Note*: This step can be performed on-demand or precomputed for a set of key views [S3, unofficial].

**Step 3: Interactive Viewing**
1.  Render the Key Views and the Proxy Surface interactively on current graphics hardware [S3, unofficial].
2.  The Proxy Surface is rendered first [G].
3.  The Key Views are composited behind the Proxy Surface as opacity light fields [S3, unofficial].
4.  The user can modify the Proxy Surface (e.g., add clipping planes) to reveal interior structure without re-rendering the volume [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard front-to-back compositing formula for ray slices [G]
# C_out = C_in + C_v * alpha_v * (1.0 - alpha_in)
# alpha_out = alpha_in + alpha_v * (1.0 - alpha_in)

def get_slice_positions(view_direction, volume_bounds, num_slices):
    # Returns a list of distances along the view direction from the viewpoint
    # to the slice planes, spaced to cover the volume bounds.
    step = volume_bounds.depth / num_slices
    return [i * step for i in range(num_slices)]

def clip_volume(volume_data, slice_plane_pos, view_direction):
    # Returns the subset of volume_data located between the slice plane
    # and the viewpoint (back-to-front relative to view).
    return volume_data[slice_plane_pos:]

def render_volume(clipped_volume, view_direction):
    # Performs back-to-front compositing along rays in view_direction.
    # Returns an RGBA image where each pixel stores accumulated color C
    # and opacity alpha from the slice plane to the viewpoint.
    C = [0.0, 0.0, 0.0]
    alpha = 0.0
    for voxel in clipped_volume:
        # Standard alpha compositing [G]
        alpha_new = alpha + voxel.alpha * (1.0 - alpha)
        C = [C[i] + voxel.color[i] * voxel.alpha * (1.0 - alpha) for i in range(3)]
        alpha = alpha_new
    return {'C': C, 'alpha': alpha}

def is_slice_visible(slice_plane_pos, proxy_surface, viewpoint, view_direction):
    # Returns True if the slice plane is behind the proxy surface
    # relative to the viewpoint along the view direction.
    view_to_slice = slice_plane_pos - viewpoint
    view_to_proxy = proxy_surface - viewpoint
    proj_slice = dot(view_to_slice, view_direction)
    proj_proxy = dot(view_to_proxy, view_direction)
    return proj_slice > proj_proxy

def depth_along_view(slice_plane_pos, viewpoint, view_direction):
    view_to_slice = slice_plane_pos - viewpoint
    return dot(view_to_slice, view_direction)

def render_proxy(proxy_surface):
    # Rasterizes the proxy surface geometry.
    pass

def render_textured_quad(rgba_image, slice_plane_pos, viewpoint, view_direction):
    # Maps the precomputed RGBA image onto a quad geometry positioned
    # at slice_plane_pos, oriented towards viewpoint.
    # Standard GPU rasterization with alpha blending [G]
    pass

def preprocess_volume(volume_data, viewpoints, proxy_surface, num_slices_per_view):
    ray_slices = {}
    for viewpoint in viewpoints:
        slices_for_view = []
        positions = get_slice_positions(viewpoint.direction, volume_data.bounds, num_slices_per_view)
        for pos in positions:
            clipped = clip_volume(volume_data, pos, viewpoint.direction)
            rgba = render_volume(clipped, viewpoint.direction)
            slices_for_view.append({'position': pos, 'image': rgba, 'viewpoint': viewpoint})
        ray_slices[viewpoint] = slices_for_view
    return ray_slices, proxy_surface

def render_interactive(ray_slices, proxy_surface, current_viewpoint, current_view_direction):
    visible_slices = []
    for viewpoint, slices in ray_slices.items():
        for s in slices:
            if is_slice_visible(s['position'], proxy_surface, current_viewpoint, current_view_direction):
                visible_slices.append(s)
    visible_slices.sort(key=lambda s: depth_along_view(s['position'], current_viewpoint, current_view_direction))
    render_proxy(proxy_surface)
    for s in visible_slices:
        render_textured_quad(s['image'], s['position'], current_viewpoint, current_view_direction)
```

### Parameters and Edge Cases
*   **Number of Ray Slices**: Adjustable per viewpoint [S3, unofficial]. Dataset-dependent (e.g., anisotropic data may require more slices along one axis) [S3, unofficial].
*   **Compression**: Ray slices can be compressed [S3, unofficial]. PNG is used for lossless compression; JPEG 2000 or other methods can be used for lossy compression with higher ratios [S3, unofficial].
*   **Visual Artifacts**: Artifacts appear as the model is rotated away from an axis-aligned view [S1]. These result from volume subdivision along an axis-aligned view but rendered using a non-axis-aligned orientation [S1]. Objects viewed within a cone of about sixteen degrees are relatively free of artifacts [S1].
*   **Remedy for Artifacts**: In implementations like Visapult, the best view axis is computed per-frame, and the back end selects from X-, Y-, or Z-axis aligned data slabs to maintain near axis-alignment [S1].
*   **Geometry Extension**: The basic algorithm uses a single quadrilateral per slab [S1]. An extension replaces this with a quadrilateral mesh using offsets from the base plane to add a depth component [S1].

## Operating characteristics
*   **Time Complexity**: Preprocessing is performed once; interactive rendering is per-frame [S3, unofficial]. Exact asymptotic formulas are not given in the sources [G].
*   **Memory Complexity**: Depends on the number of viewpoints, slices per viewpoint, and image resolution; compressed formats reduce storage [S3, unofficial]. Exact asymptotic formulas are not given in the sources [G].
*   **Performance**: Enables interactive rates for arbitrarily large datasets on current graphics hardware by separating rendering from viewing [S3, unofficial].
*   **Strengths**: No restriction on viewpoints; allows arbitrary clipping surfaces to reveal interior structure without volumetric re-rendering; independent of volume rendering system and dataset representation [S3, unofficial].
*   **Limitations**: Visual artifacts when rotating away from axis-aligned views; requires precomputation of ray slices; trade-off between computational power and bandwidth (in distributed settings) [S1][S2, unofficial].
*   **When to Use**: When interactive exploration of large volumes with interior clipping is required, and precomputation time is acceptable [S3, unofficial].
*   **When Not to Use**: When real-time dynamic changes to the volume data itself are required (not just viewpoint/proxy changes) [S3, unofficial].

## Background
IBRAVR was originally described in a paper by Mueller & Crawfis in 1999 [S2, unofficial]. The method was further developed and presented as "Image-Based Volume Rendering with Opacity Light Fields" by Meyer, Pfister, Hansen, and Johnson [S3, unofficial]. It addresses the limitations of previous IBVR methods that either did not allow opacity in final rendering or were limited to a viewing cone [S3, unofficial]. Unlike Chen et al. who stored preprocessed images for surface reconstruction without opacity, and Mueller et al. who blended images with opacity only for external views within a limited cone, this method stores volume integral information for each viewpoint, allowing internal structure viewing and unrestricted external viewpoints [S3, unofficial]. The method is independent of the volume rendering system and dataset representation, working for irregular grids and rectilinear volumes [S3, unofficial].

## Sources
[S1] Using High-Speed WANs and Network Data Caches to Enable Remote and Distributed Visualization, https://doi.org/10.5555/370049.370397, fetched 2026-10-26
[S2] Cactus and Visapult: A case study of ultra-high performance distributed visualization using connectionless protocols, https://digital.library.unt.edu/ark:/67531/metadc739063/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
[S3] Image-Based Volume Rendering with Opacity Light Fields, https://publications.sci.utah.edu/publications/SCITechReports/UUSCI-2005-002.pdf, fetched 2026-10-29 (unofficial)
