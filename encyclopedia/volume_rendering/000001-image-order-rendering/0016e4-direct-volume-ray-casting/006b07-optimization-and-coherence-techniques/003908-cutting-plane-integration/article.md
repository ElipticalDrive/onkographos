# Cutting Plane Integration

Also called: CuttingPlaneRender, Interactive Cutting Plane, Volume Cutting Planes

## Overview
Cutting Plane Integration is an interactive volume rendering technique that dynamically slices a 3D dataset using one or more user-defined clipping planes to expose internal structures [S1, unofficial][S2]. It differs from standard clipping by explicitly visualizing the cut surface geometry alongside the volume, rendering a semi-transparent plane mesh and normal arrow to indicate the slice location [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset, camera parameters, and user-defined plane parameters (position, rotation, orientation) [S1, unofficial].
*   **Output:** A 2D image where the volume is rendered up to the clipping plane(s), with the clipping plane surface and normal vector rendered on top [S1, unofficial].

**Data Structures:**
*   **Volume Data:** A 1D array of floats normalized to $[0, 1]$ [S1, unofficial].
*   **Clipping Plane:** Defined by a position vector $\mathbf{p}_{plane}$ and a normal vector $\mathbf{n}$ [G].
*   **Plane Mesh:** A geometric primitive rendered with transparency [S1, unofficial].

**Steps:**
1.  **Initialize Plane Position:** Map a normalized height parameter $h \in [0, 1]$ to the world Z-axis position using $z_{plane} = 200 - 400 \cdot h$ [S1, unofficial].
2.  **Apply Rotation:** Convert rotation angles $\theta_x$ (around X) and $\theta_y$ (around Y) from degrees to radians, and add $\pi$ to $\theta_y$ if the `renderAbove` flag is true [S1, unofficial].
3.  **Update Raycasting Uniforms:** Pass the plane's world position and normal to the volume rendering shader [S1, unofficial].
4.  **Render Volume:** Perform standard direct volume ray casting, blending the data slice polygons [S2].
5.  **Render Plane Geometry:** Draw the semi-transparent plane mesh at the calculated position [S1, unofficial].
6.  **Render Normal Indicator:** Draw an arrow originating from the plane center along the normal vector, disabling depth testing to ensure visibility [S1, unofficial].

**Parameters:**
*   `planeHeight`: Normalized float $[0, 1]$ controlling the Z-position [S1, unofficial].
*   `planeRotX`, `planeRotY`: Rotation angles in degrees [S1, unofficial].
*   `renderAbove`: Boolean flag flipping the plane 180° around Y [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The linear mapping of `planeHeight` to world coordinates is specific to the scene scale (200 to -200 range in the example) [S1, unofficial].
*   **Depth Sorting:** The normal arrow must disable depth testing (`depthTest = false`) and depth writing (`depthWrite = false`) to render correctly over the volume and plane [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_cutting_plane(plane_height, plane_rot_x, plane_rot_y, render_above):
    # 1. Map normalized height to world Z position
    z_world = 200.0 - 400.0 * plane_height
    
    # 2. Convert degrees to radians
    rot_x_rad = math.radians(plane_rot_x)
    rot_y_rad = math.radians(plane_rot_y)
    
    # Apply 180 degree offset if renderAbove is true
    if render_above:
        rot_y_rad += math.pi
        
    # 3. Construct initial normal along Z-axis and apply rotations
    nx, ny, nz = 0.0, 0.0, 1.0
    
    # Rotate around X axis
    ny_x = ny * math.cos(rot_x_rad) - nz * math.sin(rot_x_rad)
    nz_x = ny * math.sin(rot_x_rad) + nz * math.cos(rot_x_rad)
    ny, nz = ny_x, nz_x
    
    # Rotate around Y axis
    nx_y = nx * math.cos(rot_y_rad) + nz * math.sin(rot_y_rad)
    nz_y = -nx * math.sin(rot_y_rad) + nz * math.cos(rot_y_rad)
    nx, nz = nx_y, nz_y
    
    plane_position = (0.0, 0.0, z_world)
    plane_normal = (nx, ny, nz)
    
    # Note: Sources do not specify exact API calls for updating rendering state.
    # volume_shader.set_uniform("clipping_plane_position", plane_position)
    # volume_shader.set_uniform("clipping_plane_normal", plane_normal)
    # plane_mesh.position = plane_position
    # plane_mesh.rotation = (rot_x_rad, rot_y_rad, 0)
    # normal_arrow.position = plane_position
    # normal_arrow.direction = plane_normal
    # normal_arrow.line.material.depth_test = False
    # normal_arrow.line.material.depth_write = False
    
    return plane_position, plane_normal, (rot_x_rad, rot_y_rad, 0)
```

## Subtopics

### [Region of Interest (ROI) Rendering](10737-region-of-interest-roi-rendering.md)
Region of Interest (ROI) rendering limits the visualization to a user-defined sub-volume, allowing focused exploration of internal structures while suppressing surrounding clutter. It differs from standard clipping planes by supporting arbitrary geometric envelopes (e.g., spheres, closed meshes) or auxiliary masks, rather than restricting the view to half-spaces defined by the camera or a single plane. While it aims to reduce visual clutter, simple clipping may be unfeasible to completely eliminate occlusion if the ROI is encompassed by structures with similar intensity ranges, and aggressive clipping can remove important contextual information.

### Cutting and Near Clip Planes
This variant uses a root-finding based method to realize cutting planes and near-clip planes during volume rendering compositing [S3]. For cutting planes, the plane is defined by a point $g_0 \in G$ and a normal $\mathbf{n}$; if $(\mathbf{n} \cdot g_{In} - g_0)$ and $(\mathbf{n} \cdot g_{Out} - g_0)$ have opposite signs, the view-ray $\gamma$ between $g_{In}$ and $g_{Out}$ intersects the plane [S3]. For the near-clip plane, an odd number of ray-surface intersections indicates the near plane is inside the volume [S3]. The intersection point $g^* \in G$ is found using trivial formulas, and the corresponding point $p^* \in P$ is solved by finding the root of $\phi(p^*) - g^* = 0$ using a root-finding algorithm [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Interactive exploration of internal structures; simple to implement; provides visual feedback of the cut location [S1, unofficial][S2].
*   **Limitations:** Limited to planar cuts unless extended to ROI rendering [S2].
*   **When to use:** Interactive exploration where users need to slice through data [S1, unofficial][S2].
*   **When not to use:** When complex, non-planar clipping is required or when maximum performance is critical and interactivity is not needed [G].

## Background
The technique is implemented in interactive visualization toolkits [S1, unofficial]. A root-finding variant for pixel-accurate geometry during compositing was introduced in isogeometric volume visualization research [S3].

## Sources
[S1] SubairProject1/Volume-Rendering-Visualization-Project, https://github.com/SubairProject1/Volume-Rendering-Visualization-Project, fetched 2026-10-26 (unofficial)
[S2] 13.10 Volume Cutting Planes, https://www.opengl.org/archives/resources/code/samples/advanced/advanced97/notes/node193.html, fetched 2026-10-28
[S3] Interactive Isogeometric Volume Visualization with Pixel-Accurate Geometry, https://doi.org/10.1109/tvcg.2015.2430337, fetched 2026-10-28
