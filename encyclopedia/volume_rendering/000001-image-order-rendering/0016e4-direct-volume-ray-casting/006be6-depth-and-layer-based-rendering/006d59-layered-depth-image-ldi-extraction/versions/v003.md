# Layered Depth Image (LDI) extraction

Also called: LDI extraction

## Overview
LDI extraction is a view-dependent method that reduces the ray traversal count to the scene's depth complexity [S1, unofficial]. Unlike [Two-Pass Depth Ray Casting](3377-two-pass-depth-ray-casting.md) which uses geometric bounding boxes, or [Multi-layer Volume Ray Casting](9441-multi-layer-volume-ray-casting.md) which uses pre-computed static layers, LDI extraction derives integration intervals dynamically from rendered depth images, making it sensitive to the specific model and view [G].

## How it works
**Inputs:** 3D volume data and camera parameters (position, orientation, projection) [G].
**Outputs:** An LDI buffer containing sorted depth values per pixel [G].

**Data Structures:**
The LDI buffer is an array of lists, one per pixel $(u, v)$ [G]. Each list contains depth values $t$ sorted in front-to-back order [G].

**Steps:**
1. **Render Depth Images:** Render the volume's bounding geometry to a depth buffer to capture visible surface depths [G].
2. **Download Depths:** Read the depth images from video memory [S1, unofficial].
3. **Sort Depths:** Resort the depth lists pixel-by-pixel on the CPU to establish front-to-back ordering [S1, unofficial].
4. **Construct LDI:** Populate the LDI buffer with the sorted depth lists [G].
5. **Ray Casting (Downstream):** Use the LDI buffer to define integration intervals $[t_{\text{start}}, t_{\text{end}}]$ for the volume rendering equation, as described in [Depth and Layer-Based Rendering](20975-depth-and-layer-based-rendering.md) [G].

**Formulas:**
Integration intervals are defined as $[t_{\text{start}}, t_{\text{end}}]$ where $t_{\text{start}}$ and $t_{\text{end}}$ are the front and back depth values extracted per pixel [G]. Sample positions are computed as $t_i = t_{\text{start}} + i \cdot \Delta t$ with $\Delta t = (t_{\text{end}} - t_{\text{start}}) / N_{\text{seg}}$ [G].

**Parameters:**
Typical segment count $N_{\text{seg}}$ and sampling density are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **CPU Bottleneck:** The method requires downloading depth images from video memory and resorting depth lists pixel-by-pixel on the CPU, which significantly impacts efficiency, especially at high volume resolutions [S1, unofficial].
- **View Dependence:** The LDI must be regenerated for every new view, making it unsuitable for static scenes with camera movement unless caching strategies are employed [G].

## Subtopics

### [Volumetric Depth Sprite (VDS)](23422-volumetric-depth-sprite-vds.md)
Extends LDI by storing depth values in a 3D texture for fast point-in-volume tests, optimized for volumetric parity rather than just rendering.

## Operating characteristics
- **Time Complexity:** Dominated by the depth extraction and CPU sorting steps, with efficiency greatly affected by volume resolution [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** The approach is simple, robust and easy-to-implement [S1, unofficial].
- **Limitations:** High CPU overhead due to data transfer and sorting; view-dependent; not suitable for real-time if depth complexity is high or resolution is very large [S1, unofficial].

## Background
LDI extraction was presented as part of a scheme for real-time voxelization of complex models, aiming to represent resultant volumes as 2D textures for efficient implementation on PC graphics hardware [S1, unofficial].

## Sources
[S1] Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
