# Near Plane Clipping Correction

Also called: Camera Inside Volume Handling, Dynamic Mesh Scaling for Camera Inside Volume, Inside-Volume Volume Rendering via Backface Raycasting, Mesh Manipulation for Volume Control, Near Clipping Plane Hole Filling

## Overview
Near Plane Clipping Correction is a technique for rendering volumetric data when the camera viewpoint is located inside the volume bounds, a scenario where standard bounding-box ray setups fail because the near clipping plane intersects the front faces of the volume, creating holes in the ray entry data [S1, S2, unofficial]. It resolves these holes by rasterizing the volume bounding box's back faces, marking clipped regions with a negative green channel value, and correcting ray origins and depths in the fragment shader [S2, S3, unofficial]. It sets itself apart from alternative mesh-manipulation approaches by handling the correction entirely within the rendering pipeline and shader, avoiding external vertex coordinate changes [S2, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera position in world coordinates, volume bounding box defined by axes and lengths, RayData texture storing precomputed ray entry points and marching distances, and near clipping plane geometry [S1, S2, unofficial].
*   **Output:** Corrected ray origins and entry distances for pixels where the camera is inside the volume or the near plane clips the front faces [S2, unofficial].

**Data Structures:**
*   **Volume Box Matrix ($M_{vol}$):** A $4 \times 4$ matrix defining the local coordinate system of the volume [S1, unofficial]. Columns 0-2 contain `vec4(axis_direction * length, 0)` for the x, y, and z axes respectively [S1, unofficial]. Column 3 contains `vec4(tx, ty, tz, 1)` representing the box position [S1, unofficial].
*   **Inverse Volume Box Matrix ($M_{inv}$):** The inverse of $M_{vol}$, used to transform world coordinates to the local unit cube $(0,0,0)-(1,1,1)$ [S1, unofficial].
*   **RayData Texture:** A texture storing ray entry positions and depths [S2, unofficial]. It is cleared to zero before rendering [S2, unofficial].
*   **AABB Structure:** Defines the unit bounding box with `min` at `(0,0,0)` and `max` at `(1,1,1)` [S1, unofficial].

**Numbered Steps:**
1.  **Coordinate System Transformation:** Construct $M_{vol}$ using the volume box axes and their lengths [S1, unofficial]. Compute $M_{inv} = M_{vol}^{-1}$ [S1, unofficial]. Transform the camera position from world coordinates to the local unit cube coordinate system: $\mathbf{p}_{local} = M_{inv} \cdot [\mathbf{p}_{cam}, 1]^T$ [S1, unofficial]. The resulting $\mathbf{p}_{local}$ is passed to the shader as `LOCAL_CAM_POS` [S1, unofficial].
2.  **Marking Clipped Regions (Back-face Rasterization):** Clear the RayData texture to zero [S2, unofficial]. Render only the back faces of the volume bounding box (vertices at $(0,0,0)$ to $(1,1,1)$ in the local system) [S1, unofficial]. Pass the interpolated local unit texture coordinates (`vLocalUnitTexCoord`) to the shader [S1, unofficial]. In the fragment shader, write a negative color value into the green channel of the RayData texture for these pixels [S2, unofficial]. This marks pixels where back faces were rendered but front faces were clipped by the near plane [S2, unofficial].
3.  **Rasterization Sequence for Depth Correction:** [S3, unofficial] specifies a three-step rasterization pass to populate depth and color buffers correctly: (1) Disable depth buffer, enable color buffer, rasterize the entire near clipping plane. (2) Enable depth buffer, disable color buffer, rasterize the nearest back faces of active bricks. (3) Enable depth buffer, enable color buffer, rasterize the nearest front faces of active bricks.
4.  **Shader Correction for Marked Pixels:** Identify pixels where the green channel is negative (indicating clipped front faces) [S2, unofficial]. For these pixels, explicitly initialize the ray entry position to the texture-space position of the corresponding point on the near plane [S2, unofficial]. Correct the depth value read from the RayData texture by subtracting the distance from the eye to the corresponding point on the near plane [S2, unofficial].
5.  **Ray Setup and Marching Start Position:** Define the ray origin as `LOCAL_CAM_POS` [S1, unofficial]. Define the ray direction as the normalized vector from the camera to the back-face vertex coordinate [S1, unofficial]. Calculate the entry distance $t$ to the unit AABB $(0,0,0)-(1,1,1)$ using the slab method [S1, unofficial]. Determine the start position for the raymarching loop by mixing between the camera position and the front-face intersection point based on the sign of $t$ [S1, unofficial]. If $t > 0$ (camera outside), use the front face intersection; if $t \le 0$ (camera inside), use the camera position [S1, unofficial].

**Formulas:**
*   $\mathbf{r}_{dir} = \text{normalize}(\mathbf{v}_{LocalUnitTexCoord} - \mathbf{LOCAL\_CAM\_POS})$ [S1, unofficial]
*   $\mathbf{r}_{InvDir} = 1.0 / \mathbf{r}_{dir}$ [S1, unofficial]
*   $\mathbf{t}_{Minima} = (\mathbf{b}_{min} - \mathbf{r}_{origin}) \cdot \mathbf{r}_{InvDir}$ [S1, unofficial]
*   $\mathbf{t}_{Maxima} = (\mathbf{b}_{max} - \mathbf{r}_{origin}) \cdot \mathbf{r}_{InvDir}$ [S1, unofficial]
*   $\mathbf{t}_{Entries} = \min(\mathbf{t}_{Minima}, \mathbf{t}_{Maxima})$ [S1, unofficial]
*   $t_{MaxEntry} = \max(\mathbf{t}_{Entries}.x, \mathbf{t}_{Entries}.y, \mathbf{t}_{Entries}.z)$ [S1, unofficial]
*   $\mathbf{p}_{front} = \mathbf{r}_{origin} + \mathbf{r}_{dir} \cdot t$ [S1, unofficial]
*   $\mathbf{useFrontCoord} = 0.5 + 0.5 \cdot \text{sign}(t)$ [S1, unofficial]
*   $\mathbf{startPos} = \text{mix}(\mathbf{LOCAL\_CAM\_POS}, \mathbf{p}_{front}, \mathbf{useFrontCoord})$ [S1, unofficial]
Where $\mathbf{r}_{origin}$ is `LOCAL_CAM_POS`, $\mathbf{v}_{LocalUnitTexCoord}$ is the interpolated back-face coordinate, $\mathbf{b}_{min}$ and $\mathbf{b}_{max}$ are the unit AABB bounds, and $\text{sign}(t)$ returns $1$ for $t>0$, $0$ for $t=0$, and $-1$ for $t<0$ [S1, unofficial].

**Parameters with Typical Values:**
*   **Volume Box:** Defined by axes and lengths. The local coordinate system maps to $(0,0,0)-(1,1,1)$ [S1, unofficial].
*   **RayData Texture:** Cleared to zero before rendering [S2, unofficial].
*   **Green Channel Marker:** Negative value used to indicate clipped front faces [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Camera Inside Volume:** Standard bounding-box ray setups fail because the near clipping plane intersects the front faces, creating holes in the ray entry data [S1, S2, unofficial].
*   **Degenerate Input:** If the camera is exactly on the boundary of the volume, the sign of $t$ determines the behavior. The `mix` function with `sign(t)` handles this by preferring the camera position if $t \le 0$ [S1, unofficial].
*   **Rasterization State Dependency:** The method requires precise toggling of depth and color buffers across three passes, which can complicate integration with other rendering passes [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_unit_aabb_entry(origin, direction):
    # Source computes inverse direction directly [S1, unofficial]
    inv_dir = [1.0 / d for d in direction]
    b_min = [0.0, 0.0, 0.0]
    b_max = [1.0, 1.0, 1.0]
    t_minima = [(b_min[i] - origin[i]) * inv_dir[i] for i in range(3)]
    t_maxima = [(b_max[i] - origin[i]) * inv_dir[i] for i in range(3)]
    t_entries = [min(t_minima[i], t_maxima[i]) for i in range(3)]
    # Standard slab method: max of the minimums gives the first entry distance
    t_max_entry = max(t_entries[0], t_entries[1], t_entries[2])
    return t_max_entry

def get_closer_pos(camera, front_face_intersection, t):
    # sign(t) returns 1.0, -1.0, or 0.0
    sign_t = 1.0 if t > 0.0 else (-1.0 if t < 0.0 else 0.0)
    use_front = 0.5 + 0.5 * sign_t
    return [camera[i] + use_front * (front_face_intersection[i] - camera[i]) for i in range(3)]

def compute_ray_setup(local_cam_pos, v_local_unit_tex_coord):
    origin = local_cam_pos
    direction = [v_local_unit_tex_coord[i] - local_cam_pos[i] for i in range(3)]
    mag = math.sqrt(sum(x*x for x in direction))
    direction = [d / mag for d in direction]

    t = get_unit_aabb_entry(origin, direction)
    front_face_local = [origin[i] + direction[i] * t for i in range(3)]
    start_pos = get_closer_pos(local_cam_pos, front_face_local, t)

    return origin, direction, start_pos, v_local_unit_tex_coord
```

## Subtopics

### [Viewpoint Inside Volume Ray Setup](8369-viewpoint-inside-volume-ray-setup.md)
This method enables volume ray casting when the camera viewpoint is located inside the volume (e.g., virtual colonoscopy), a scenario where standard bounding-box ray setups fail because the near clipping plane intersects the front faces of the volume, creating holes in the ray entry data. It extends the image-based ray setup by intersecting rays with explicit polygonal geometry to correctly determine entry points and clip internal surfaces, allowing for hybrid rendering of isosurfaces and direct volume rendering.

## Operating characteristics
*   **Time Complexity:** The correction adds a constant number of rasterization passes (near plane, back faces, front faces) and a simple shader calculation per pixel [S2, S3, unofficial]. The overall complexity is dominated by the raymarching loop, which scales linearly with the number of samples per pixel [S2, unofficial].
*   **Memory Complexity:** Requires the RayData texture to store entry points and depths, scaling with the screen resolution [S2, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales with the resolution of the RayData texture and the number of samples in the raymarching loop [S2, unofficial].
*   **Strengths:** Correctly handles camera positions inside the volume and near-plane clipping artifacts, enabling immersive viewing experiences like virtual colonoscopy [S1, S2, S3, unofficial].
*   **Limitations:** Requires explicit rasterization of the volume bounding box and near clipping plane with specific depth buffer states [S2, S3, unofficial]. Alternative mesh-manipulation approaches create bottlenecks outside the shader and complicate non-axis-aligned slicing [S4, unofficial].
*   **When to Use:** When the camera viewpoint is inside the volume or when the near clipping plane intersects the front faces of the volume [S1, S2, S3, unofficial].
*   **When Not to Use:** When the camera is always outside the volume and the near plane does not intersect the front faces [S1, S2, unofficial].

## Background
*   **Origin:** The technique is described in the context of GPU-based volume raycasting, particularly for handling fluid volumes and immersive viewpoints [S2, S3, unofficial].
*   **History and Development:** The method is detailed in "Real-Time Simulation and Rendering of 3D Fluids" (GPU Gems 3) and "Advanced Illumination Techniques for GPU-Based Volume Raycasting" [S2, S3, unofficial].
*   **Where it is Used:** Virtual colonoscopy, immersive fluid visualization, and any application requiring camera movement inside volumetric data [S1, S3, unofficial].

## Sources
[S1] Volume rendering from inside volume, https://stackoverflow.com/questions/30235879/volume-rendering-from-inside-volume, fetched 2026-10-27 (unofficial)
[S2] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S3] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
[S4] PDF VR Volume Rendering - University of Washington, https://courses.cs.washington.edu/courses/cse490v/20wi/public/report_09.pdf, fetched 2026-10-29 (unofficial)
