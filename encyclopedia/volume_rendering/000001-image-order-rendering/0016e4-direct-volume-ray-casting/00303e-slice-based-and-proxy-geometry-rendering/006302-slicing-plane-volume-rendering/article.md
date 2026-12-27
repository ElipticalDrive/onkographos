# Slicing Plane Volume Rendering
Also called: sliced-based algorithm, slicing plane framework, three-pass volume rendering

## Overview
Slicing Plane Volume Rendering is an image-order direct volume ray casting method that decomposes a 3D density volume into a series of view-aligned 2D planes [S1]. It solves the problem of efficient hardware-accelerated volume visualization by rasterizing these planes front-to-back and blending the results, allowing complex lighting models to be applied per fragment [S1]. It differs from standard texture-based volume rendering by explicitly generating geometric slice primitives rather than relying solely on ray-marching through a 3D texture, and it differs from proxy geometry methods by using planes that are strictly aligned to the camera view direction for every frame [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D density volume stored as a 3D texture map [S1].
*   **Output:** A 2D image with accumulated lighting contributions [S1].

**Data Structures:**
*   **3D Texture:** Stores the scalar density values of the volume [S1].
*   **Slice Geometry:** A series of planar polygons intersecting the volume bounding box [G].
*   **Precomputed Data:** The distance from each sample point to the light source (`l_light`) is precomputed and stored for all sample points in the volume [S1].

**Parameters:**
*   **Slice Spacing:** Planes are equally spaced along the view direction [S1].
*   **Scattering Phase Function:** The Henyey-Greenstein phase function is used, parameterized by the mean cosine of the scattering angle $g$ [S1].
*   **Blending:** Front-to-back alpha blending is used to accumulate results [G].
*   **Adaptive Resolution:** The algorithm can operate incrementally by altering the volume raster resolution, starting at $32^3$ and increasing to $64^3$, $128^3$, etc. [S2, unofficial].

**Steps:**
1.  **View-Aligned Slice Generation:** For each frame, generate a series of planes equally spaced along the view direction that intersect the volume [S1].
2.  **Cut Plane Projection:** Project the image plane into the volume at regular intervals to produce cut planes perpendicular to the view ray and parallel to the image plane [S2, unofficial].
3.  **Polygon Generation:** Intersect each cut plane with the volume voxels to produce a polygon list [S2, unofficial].
4.  **Texture Coordinate Assignment:** Assign 3D texture coordinates to the vertices of each plane corresponding to the density volume [S1].
5.  **Front-to-Back Rendering:** Render the planes in front-to-back order relative to the camera [S1].
6.  **Fragment Processing (Per Slice):** For each fragment inside the medium volume on a slice, execute the lighting passes [S1].
7.  **Accumulation:** Add the contributions to the total accumulated lighting $L_{total}$ [S1].

**Formulas:**
*   **Henyey-Greenstein Phase Function:**
    $$P(\theta) = \frac{1 - g^2}{4\pi(1 + g^2 - 2g \cos \theta)^{3/2}}$$
    where $g$ is the mean cosine of the scattering angle [S1].
*   **Direct Lighting ($L_{direct}$):**
    $$L_{direct} = L \cdot s_m \cdot P \cdot atten \cdot \Delta l$$
    where $L$ is light intensity, $s_m$ is the material scattering coefficient, $P$ is the phase function, $atten$ is attenuation, and $\Delta l$ is the slice thickness [S1].
*   **Attenuation:**
    $$atten = \exp(-(c/b) \cdot l)$$
    where $l$ is the path length [S1].
*   **Multiple Scattering ($L_{indirect}$):**
    $$L_{indirect} = L_{blurred} \cdot 2\langle h_b \theta \rangle_w \cdot P_{MS} \cdot atten \cdot \Delta l$$
    where $L_{blurred}$ is the blurred light image, $P_{MS}$ is the multiple scattering phase function, and $atten = \exp(-\gamma (c/b) \cdot l)^2$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    return [x / math.sqrt(sum(x**2 for x in v)) for x in v]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def distance(a, b):
    return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))

def render_slices(volume_bounds, camera_pos, camera_dir, slice_spacing, light_intensity, scattering_coeff, g, c, b, gamma, slice_thickness):
    # 1. Generate view-aligned planes equally spaced along the view direction [S1]
    planes = []
    t = 0.0
    while t < volume_bounds.depth:
        normal = normalize(camera_dir)
        d = -dot(normal, camera_pos) + t
        planes.append({'normal': normal, 'd': d})
        t += slice_spacing

    # 2. Intersect cut planes with volume to produce polygon list [S2, unofficial]
    polygons = []
    for plane in planes:
        # Efficiently find intersected voxels along one axis, then fill [S2, unofficial]
        voxels = find_intersected_voxels(plane, volume_bounds)
        for voxel in voxels:
            # Generate polygon using a case table similar to marching cubes [S2, unofficial]
            poly = generate_polygon_from_intersection(plane, voxel)
            polygons.append(poly)

    # 3. Sort polygons front-to-back relative to camera [S2, unofficial]
    polygons.sort(key=lambda p: dot(p.centroid, normalize(camera_dir)))

    L_total = 0.0
    for poly in polygons:
        # 4. Rasterize polygon and process fragments [G]
        for frag in rasterize_polygon(poly):
            pos = frag.world_position

            # Pass 1: Preliminary computation
            l_eye = distance(pos, camera_pos)
            s_eye = distance(light_intensity, pos)
            w = compute_blur_width(l_eye, s_eye)
            L_blurred = sample_blurred_light_image(frag.uv, w)

            # Pass 2: Single Scattering
            view_dir = normalize(camera_pos - pos)
            light_dir = normalize(light_intensity - pos)
            cos_theta = dot(view_dir, light_dir)
            P = (1 - g**2) / (4 * math.pi * (1 + g**2 - 2 * g * cos_theta)**1.5)
            atten = math.exp(-(c / b) * l_eye)
            L_direct = light_intensity * scattering_coeff * P * atten * slice_thickness

            # Pass 3: Multiple Scattering
            P_MS = multiple_scattering_phase(cos_theta, g)
            atten_ms = math.exp(-gamma * (c / b) * l_eye) ** 2
            factor = 2 * sample_blur_factor(w)
            L_indirect = L_blurred * factor * P_MS * atten_ms * slice_thickness

            # Composite
            L_total = L_total + L_direct + L_indirect

    return L_total
```

**Edge Cases and Pitfalls:**
*   **Orthogonal View:** When the viewing direction becomes orthogonal to the slice planes, the slices may disappear due to back-face culling [S2, unofficial].
*   **Performance:** Implementing single and multiple scattering in separate passes is less efficient [S1].
*   **Intersection Efficiency:** Checking each voxel separately is $\Theta(n^3)$ [S2, unofficial].
*   **Coherency:** Adjacent intersected voxels share polygon vertices and edges [S2, unofficial].
*   **Hidden Voxel Problem:** Polygons must be rendered semi-transparently in front-to-back order to solve the hidden voxel problem [S2, unofficial].
*   **Data Type Requirement:** The algorithm assumes the partial volume effect and requires point samples of a continuously varying 3D scalar field [S2, unofficial].
*   **Shading Requirements:** Color and normal at each polygon vertex are interpolated from surrounding voxels, requiring support for Gouraud and Phong shading [S2, unofficial].

## Subtopics

### DoubleSide Slice Rendering
A technique to prevent volume rendering slices from disappearing when they become orthogonal to the viewing direction by enabling rendering of both front and back faces of the plane geometry [S2, unofficial]. It is chosen when the camera view angle causes standard back-face culling to hide the slice planes. Implementation involves setting the material side property to `DoubleSide` (e.g., `THREE.DoubleSide` in Three.js) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of slices and the number of fragments per slice [G].
*   **Memory Complexity:** Requires storage for the 3D volume texture and precomputed `l_light` data for all sample points [S1].
*   **Measured Performance:** Combining single and multiple scattering passes yields a 40% performance increase over the three-pass method [S1].
*   **Strengths:** Leverages standard GPU rasterization hardware and allows for complex lighting models to be applied efficiently per fragment [S1].
*   **Limitations:** Requires regeneration of slice geometry every frame to maintain view-alignment, and performance degrades if the number of slices is very high or if the fragment shader is complex [S1].
*   **When to Use:** Suitable for real-time visualization of participating media where lighting effects are important and hardware rasterization is preferred over ray marching [S1].
*   **When Not to Use:** When the view direction changes frequently and geometry generation overhead is prohibitive, or when the volume is extremely large and memory bandwidth for 3D texture sampling is a bottleneck [S1].

## Background
The method was introduced by Cabral et al. in 1994 as a texture-based volume rendering approach using graphics hardware [S1]. It was later extended to include a lighting model for general participating media, incorporating single and multiple scattering effects [S1]. The method is widely used in scientific visualization and medical imaging for real-time volume rendering with lighting effects [S1].

## Sources
[S1] A lighting model for general participating media, https://doi.org/10.1145/1053427.1053446, fetched 2026-11-02
[S2] PDF Slice-Based Volume Rendering, https://ed-swan.github.io/publications/papers/1993_Swan-Yagel_Sliced-Based-Volume-Rendering_TR-ACCAD.pdf, fetched 2026-10-29 (unofficial)
[S3] THREE.js - How to view-align slices in volume rendering?, https://stackoverflow.com/questions/14232298/three-js-how-to-view-align-slices-in-volume-rendering, fetched 2026-10-26 (unofficial)
