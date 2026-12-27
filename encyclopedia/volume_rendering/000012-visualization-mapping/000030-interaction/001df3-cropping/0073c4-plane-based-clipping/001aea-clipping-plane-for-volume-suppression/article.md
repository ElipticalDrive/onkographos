# Clipping plane for volume suppression

Also called: Clip Plane, Clipping Plane (Front), Cut Planes, Front Cutting Plane

## Overview
Clipping plane for volume suppression is a technique that removes specific regions of a volume dataset, typically outer structures, to reveal interior details and resolve occlusion [S1, unofficial][S4][S11]. It achieves this by defining one or more planar boundaries; samples lying on the "suppressed" side of the plane are discarded or have their opacity forced to zero [S4][S7, unofficial]. Unlike [Virtual Resection](14289-virtual-resection.md), which uses deformable masks for complex cutaways, or [Selective Cutting](14293-selective-cutting.md), which removes data layer-by-layer, this method uses independently movable planar boundaries [S1, S2, unofficial]. It differs from [Clipping Plane Rendering](16913-clipping-plane-rendering.md) in that it focuses on the suppression logic itself, often integrated into the ray-casting or shading stage, whereas the sibling article may focus on the rendering pipeline integration [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dataset $V$, one or more clipping planes defined by normal vector $\mathbf{n} = (A, B, C)$ and distance $D$ (or $D_{\min}, D_{\max}$ for thick planes) [S4, S5][S7, unofficial].
*   **Output:** Rendered image where voxels satisfying the suppression condition are hidden [S4][S7, unofficial].

**Data Structures:**
A clipping plane is typically represented by the plane equation:
$$ Ax + By + Cz - D = 0 $$
where $(A, B, C)$ is the unit normal vector and $D$ is the signed distance from the origin to the plane [G].
For a "cut plane" with thickness, two parallel planes are defined:
$$ Ax + By + Cz - D_{\min} = 0 $$
$$ Ax + By + Cz - D_{\max} = 0 $$
where $D_{\min} \neq D_{\max}$ [S7, unofficial].

**Steps:**
1.  **Initialize Plane:** Define the plane parameters. For axis-aligned clipping, the normal is a basis vector (e.g., $(1,0,0)$) and $D$ is derived from the volume center and a fraction [S6, unofficial][S14]. For arbitrary clipping, the normal and $D$ are set by user interaction (e.g., point of view and two screen points) [S5].
2.  **Ray Casting / Sampling:** For each pixel, cast a ray through the volume. Sample the volume at positions $\mathbf{x}_i$ along the ray [S10, unofficial].
3.  **Distance Calculation:** Calculate the signed distance from the sample point $\mathbf{x}_i$ to the clipping plane:
    $$ d_i = \text{dot}(\mathbf{x}_i, \mathbf{n}) - D $$
    For a thick cut plane, calculate distances to both faces: $d_{\min} = \text{dot}(\mathbf{x}_i, \mathbf{n}) - D_{\min}$ and $d_{\max} = \text{dot}(\mathbf{x}_i, \mathbf{n}) - D_{\max}$ [S5][S7, unofficial].
4.  **Suppression Decision:**
    *   **Front/Back Clipping:** If $d_i < 0$ (or $>0$ depending on normal direction), the sample is suppressed [S4, S5].
    *   **Cut Plane (Inside):** If $d_{\min} \le 0 \le d_{\max}$ (or vice versa), the sample is visible [S7, unofficial].
    *   **Cut Plane (Outside):** If $d_i < d_{\min}$ or $d_i > d_{\max}$, the sample is suppressed [S7, unofficial].
5.  **Opacity Modulation (Smooth Edges):** If a falloff parameter $D_{\text{fallo}}$ is specified, modulate the opacity $\alpha$ near the edges:
    *   If outside the cut plane, $\alpha = 0$ [S7, unofficial].
    *   In the transition region (width $D_{\text{fallo}}$), multiply $\alpha$ by a linear correction factor increasing from 0 to 1 [S7, unofficial].
    *   In the interior, $\alpha$ remains unchanged [S7, unofficial].
6.  **Compositing:** Accumulate the sample's color and opacity into the frame buffer if not suppressed [S10, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clip_volume_sample(sample_pos, plane_normal, plane_dist, is_cut_plane=False, d_min=0.0, d_max=0.0, falloff_width=0.0):
    """
    Determines if a sample should be suppressed based on a clipping plane.
    
    Args:
        sample_pos: 3D vector (x, y, z) of the sample.
        plane_normal: 3D vector (A, B, C) of the plane normal.
        plane_dist: float D, distance from origin to plane.
        is_cut_plane: bool, if True, uses d_min/d_max for a thick plane.
        d_min: float, distance to inner face of cut plane.
        d_max: float, distance to outer face of cut plane.
        falloff_width: float, width of the smooth transition region.
        
    Returns:
        float: Opacity multiplier (0.0 for suppressed, 1.0 for fully visible).
    """
    # Calculate signed distance from sample to the reference plane
    dist = dot(sample_pos, plane_normal) - plane_dist
    
    if is_cut_plane:
        # Calculate distances to both faces of the cut plane
        dist_min = dot(sample_pos, plane_normal) - d_min
        dist_max = dot(sample_pos, plane_normal) - d_max
        
        # Check if sample is inside the slab between the two faces
        if min(dist_min, dist_max) <= 0 <= max(dist_min, dist_max):
            # Inside the cut plane
            if falloff_width > 0:
                # Distance to the nearest edge
                dist_to_edge = min(abs(dist_min), abs(dist_max))
                if dist_to_edge < falloff_width:
                    return dist_to_edge / falloff_width
                else:
                    return 1.0
            else:
                return 1.0
        else:
            # Outside the cut plane
            return 0.0
    else:
        # Standard front/back clipping
        if dist < 0:
            return 0.0
        else:
            return 1.0
```

**Parameters:**
*   **Plane Normal $(A,B,C)$:** Unit vector [G].
*   **Plane Distance $D$:** Distance from origin [G].
*   **Falloff Width ($D_{\text{fallo}}$):** Width of the transition region for smooth edges. Typical value: 5 voxels [S7, unofficial].
*   **Threshold:** Volume data threshold (e.g., 0.225) passed to the volume visualization constructor [S14].

**Edge Cases and Pitfalls:**
*   **Capping:** When clipping volume data, the interior is preserved. However, if clipping polygonal geometry alongside volumes, the intersected geometry may need to be "capped" to avoid holes, as clipped polygons can be empty [S3].
*   **Coordinate Systems:** Volume data coordinates may differ from scene coordinates (e.g., 'zyx' vs 'xyz'). Center calculations must reverse shape indices if necessary [S14].
*   **Non-Array Input:** If clipping plane data is not an array, updates should be skipped to avoid errors [S8, unofficial].
*   **Precision:** Signed distance calculations must handle floating-point precision near the plane boundary to avoid flickering [G].

## Subtopics

### [Virtual Resection](14289-virtual-resection.md)
Generates a deformable clipping plane from user-defined resection lines on an organ's surface, allowing complex, arbitrary-shaped cutaways. Choose when standard planar cuts are insufficient to reveal specific internal structures hidden by curved surfaces.

### [Selective Cutting](14293-selective-cutting.md)
Allows sequential, non-destructive removal of outer layers, explicitly excluding internal parts from being cut. Choose when exploring layered structures (e.g., geological strata) where preserving the integrity of inner layers is critical.

### [SFP Cutting Planes](15453-sfp-cutting-planes.md)
Integrates clipping planes into the Simulated Fluorescence Process (SFP) renderer, modulating absorption and emission transparencies rather than just terminating rays. Choose when using SFP for physical light-matter interaction modeling.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples along the ray. Clipping check is $O(1)$ per sample [S10, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory for plane parameters [G].
*   **Performance:** Real-time performance is achievable on modern GPUs, especially with hardware-accelerated clipping or early ray termination [S7, unofficial][S11].
*   **Strengths:** Effective for removing occluding outer structures to reveal interior details [S1, unofficial][S4].
*   **Limitations:** Standard planar cuts cannot produce complex, organic cutaway shapes without additional techniques like deformable masks or multiple planes [S1, unofficial]. May create sharp edges without a falloff parameter [S7, unofficial].
*   **When to Use:** When the goal is to quickly reveal internal structures by removing a uniform layer of outer data (e.g., chest wall in medical imaging) [S11].
*   **When Not to Use:** When complex, organic cutaway shapes are required (use Virtual Resection) or when layer-by-layer exploration is needed (use Selective Cutting) [S1, S2, unofficial].

## Background
Clipping planes have been a fundamental tool in volume visualization since the early days of ray casting [S10, unofficial]. The concept of using a plane to define a region of interest or to suppress occluding geometry is well-established [S10, unofficial]. The VolumePro system, a real-time ray-casting system, implements a 'cut plane' with thickness and smooth falloff [S7, unofficial]. The technique is widely used in medical imaging to remove overlying tissue (e.g., bone or fat) to visualize underlying structures [S11]. It is also supported in standard 3D graphics formats like X3D since version 3.2 [S3].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S3] Community-driven extensions to the X3D volume rendering component, https://doi.org/10.1145/3055624.3075945, fetched 2026-11-02
[S4] Visualizing inner structures in multimodal volume data, https://doi.org/10.1109/sibgra.2002.1167123, fetched 2026-10-27
[S5] Volume sculpting based on geometric tools, https://doi.org/10.1007/bf03194498, fetched 2026-10-26
[S6] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
[S7] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S8] mohammed-abo-arab/3D_WebGL_VolumeRendering, https://github.com/mohammed-abo-arab/3D_WebGL_VolumeRendering, fetched 2026-10-27 (unofficial)
[S9] Muhammed-Magdy-Abdelhady/volume-rendering-web-application, https://github.com/Muhammed-Magdy-Abdelhady/volume-rendering-web-application, fetched 2026-10-27 (unofficial)
[S10] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S11] Real-Time Volume Rendered MRI for Interventional Guidance, https://pmc.ncbi.nlm.nih.gov/articles/PMC2570028/, fetched 2026-10-27
[S12] Interactive Volume Rendering Using Multi-Dimensional Transfer Functions, https://publications.sci.utah.edu/publications/jmk01/simian-paper.pdf, fetched 2026-10-27
[S13] Volume-Rendering-Based Interactive 3D Measurement, https://pmc.ncbi.nlm.nih.gov/articles/PMC3671297/, fetched 2026-10-27 (unofficial)
[S14] Clipping planes with volume and markers - VisPy, https://vispy.org/gallery/scene/clipping_planes.html, fetched 2026-10-29
[S15] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29
[S16] AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, https://github.com/AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, fetched 2026-10-27 (unofficial)
[S17] Design of Multi-dimensional Transfer Functions Using Dimensional Reduction, https://doi.org/10.2312/vissym/eurovis07/131-138, fetched 2026-10-26
[S18] Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
[S19] Volume Rendering, Maximum Intensity Projection and, https://ryanrossi.com/sv3.php, fetched 2026-10-28 (unofficial)
[S20] IMMERSIVE VR VISUALIZATIONS BY VFIVE PART 1: DEVELOPMENT, https://doi.org/10.1142/s1793962313400035, fetched 2026-10-29
[S21] On the Value of Multi-Volume Visualization for Preoperative Planning of Cerebral AVM Surgery, https://doi.org/10.2312/VCBM/VCBM12/049-056, fetched 2026-11-05
