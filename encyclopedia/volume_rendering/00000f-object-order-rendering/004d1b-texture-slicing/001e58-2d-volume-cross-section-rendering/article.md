# 2D Volume Cross-Section Rendering

Also called: Image Reslicing, MPR, Multi-Planar Reconstruction, Multi-Planar Reformation, Orthogonal Slicing, Orthogonal slice viewing, Reslicing

## Overview
2D Volume Cross-Section Rendering (also known as Multi-Planar Reconstruction or MPR) extracts a single 2D planar slice from a 3D volumetric dataset to visualize internal structures in arbitrary orientations, such as axial, coronal, sagittal, or oblique planes [S1, unofficial][S2, unofficial][S5, unofficial][S16]. Unlike direct volume rendering which composites depth information, this method treats the slice as a 2D image where voxels are mapped to intensity or color based on a transfer function, window/level settings, or segmentation labels [S1, unofficial][S4, unofficial][S6]. It sets itself apart from siblings like [View-Aligned Slicing with 3D Textures](870-view-aligned-slicing-with-3d-textures.md) by explicitly defining a geometric cut plane (often orthogonal to axes) and resampling the volume data onto that plane, rather than projecting the entire volume along view rays [S11, unofficial][S23, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset $V$ with dimensions $[D_z, D_y, D_x]$, voxel spacing $[s_x, s_y, s_z]$, and origin $O$. A slicing plane defined by a normal vector $\mathbf{n}$ and an origin point $P_0$ (or an axis index for orthogonal slices) [S7, unofficial].
*   **Output:** A 2D image $I$ of size $W \times H$ (default resolution 512×512) [S11, unofficial].

**Data Structures:**
*   **Volume Data:** Stored as a 3D array or 3D texture [S1, unofficial][S13, unofficial]. For GPU implementations, typically loaded into a `TEXTURE0` unit with internal format `R8`, `R16UI`, or `R32F` depending on bit depth [S13, unofficial].
*   **Slice Geometry:** A quad (two triangles) representing the 2D plane in world space [S13, unofficial]. Vertices are transformed from object space to world space using a model matrix [S18]. The geometry is initialized as a 2D quad with vertices `[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]` [S13, unofficial].
*   **Transfer Function/LUT:** A mapping from scalar values to RGBA colors [S13, unofficial]. For segmentation, a Lookup Table (LUT) maps integer labels to colors [S11, unofficial][S13, unofficial].
*   **Grayscale/CT:** Apply window/level settings [S14, unofficial].
*   **GPU-based:** Render the slice quad [S18].

**Steps:**

1.  **Define Plane Orientation:**
    For orthogonal slices, the plane axes are defined by direction cosines. For example, VTK sets the Sagittal plane axes to (0,1,0), (0,0,1), (1,0,0) [S12, unofficial]. For arbitrary planes, $\mathbf{u}$ and $\mathbf{v}$ are derived from the camera's view and up vectors or user-defined axes [S8, unofficial][S11, unofficial].

2.  **Coordinate Transformation:**
    For each pixel $(i, j)$ in the output image, compute voxel coordinates [S8, unofficial].
    *   Calculate image center: $C_{img} = (W/2, H/2)$ [S8, unofficial].
    *   Calculate volume center: $C_{vol} = (D_x/2, D_y/2, D_z/2)$ [S8, unofficial].
    *   Compute voxel coordinates:
        $$ \mathbf{p} = \mathbf{u} \cdot (i - C_{img}[x]) + \mathbf{v} \cdot (j - C_{img}[y]) + C_{vol} $$

3.  **Sampling:**
    Sample the volume at $\mathbf{p}$.
    *   If $\mathbf{p}$ is outside the volume bounds, return background color/alpha 0 [G].
    *   If $\mathbf{p}$ falls between voxels, use interpolation (linear or nearest-neighbor) [S12, unofficial][S23, unofficial]. Linear interpolation is standard for CT data; nearest-neighbor is used for segmentation labels to avoid blending discrete values [S12, unofficial].

4.  **Color Mapping (Transfer Function):**
    Map the sampled scalar value $v$ to a color $C$ and opacity $\alpha$ [S6].
    *   **Grayscale/CT:** Apply window/level settings.
        $$ \text{intensity} = \text{clamp}(\lfloor 255 \cdot \frac{v - \text{windowLow}}{\text{windowHigh} - \text{windowLow}} \rfloor, 0, 255) $$
        Handle division by zero if $\text{windowHigh} == \text{windowLow}$ [S14, unofficial].
    *   **Segmentation:** Use a LUT. If $v$ is an integer label, look up RGBA in the color map [S10, unofficial][S13, unofficial].
    *   **Thresholding:** Optionally set $\alpha = 0$ if $v$ is outside $[\text{lowerThreshold}, \text{upperThreshold}]$ [S14, unofficial].

5.  **Rendering:**
    *   **CPU-based:** Iterate over pixels, compute values, write to a 2D buffer (e.g., `Uint8ClampedArray`), and upload to a WebGL texture [S14, unofficial].
    *   **GPU-based:** Render the slice quad [S13, unofficial][S18]. The vertex shader transforms vertices to world space [S18]. The fragment shader samples the 3D volume texture at the interpolated volume-space coordinates and applies the transfer function [S13, unofficial][S18].

**Pseudocode (CPU-based Reslicing):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_slice(volume, slice_axis, slice_index, width, height, window_low, window_high):
    """
    Renders a 2D slice from a 3D volume.
    volume: 3D array [z, y, x]
    slice_axis: 'x', 'y', or 'z'
    slice_index: integer index along the axis
    width, height: output image dimensions
    window_low, window_high: windowing parameters
    """
    image = [[0] * width for _ in range(height)]
    
    if slice_axis == 'z':
        for j in range(height):
            for i in range(width):
                y = j
                x = i
                val = volume[slice_index][y][x]
                image[j][i] = apply_windowing(val, window_low, window_high)
                
    elif slice_axis == 'y':
        for j in range(height):
            for i in range(width):
                z = j
                x = i
                val = volume[z][slice_index][x]
                image[j][i] = apply_windowing(val, window_low, window_high)
                
    elif slice_axis == 'x':
        for j in range(height):
            for i in range(width):
                z = j
                y = i
                val = volume[z][y][slice_index]
                image[j][i] = apply_windowing(val, window_low, window_high)
                
    return image

def apply_windowing(value, window_low, window_high):
    if window_high == window_low:
        return 0
    normalized = (value - window_low) / (window_high - window_low)
    intensity = math.floor(255 * normalized)
    return max(0, min(255, intensity))
```

## Subtopics

### [Cross Section Filter](15347-cross-section-filter.md)
Extracts a 2D plane orthogonal to a volume axis (or arbitrary orientation) and visualizes the scalar field using a color code. It produces a 2-D visualization of a 1-voxel thick slice, providing an obscure representation of external structure without full 3D rendering.

### [Orthographic Crosshair Projection](15605-orthographic-crosshair-projection.md)
Renders horizontal and vertical lines representing the intersection of the current 2D slice plane with the X, Y, and Z axes in world space, projected to the orthographic view. It overlays geometric indicators to provide spatial orientation cues.

### [Slice Viewport Scaling and Panning](21023-slice-viewport-scaling-and-panning.md)
Maps physical voxel spacing to screen pixels to maintain correct aspect ratio during zoom and pan operations. It ensures the rendered slice preserves physical proportions regardless of the display widget's dimensions.

### [GPU Volume Slicing (Canonical)](21425-gpu-volume-slicing-canonical.md)
A GPU kernel that renders a single 2D slice (coronal, sagittal, or horizontal) by mapping screen coordinates to volume coordinates using canonical orientations. It differs from the Cross Section Filter by operating as a direct pixel shader/kernel rather than a post-processing filter.

### [Curved Plane Reconstruction](22024-curved-plane-reconstruction.md)
Extracts a 2D cross-section along a user-defined curved path, typically the centerline of a tubular structure. It "unrolls" a winding structure into a straightened 2D image, distinct from standard MPR which assumes planar geometry.

### 2D Pattern to 3D Volume Mapping
Creates twenty cross-sectional images of a 3D object for printing on films based on 3D position coordinates and bright information [S32]. For a point at $(O_x, O_y, O_z)$, if $Z_n < O_z < Z_{n+1}$, the point is printed at $(O_x, O_y)$ on the film placed at $z = Z_n$ [S32]. Object data consists of 3D coordinates and RGB bright information [S32]. Twenty films are placed at $z = Z_1, \dots, Z_{20}$ with 0.5 mm acrylic spacers [S32]. Quantum yields are Red 0.43, Green 0.85, Blue 0.89 [S32].

### 4D Hyper-Slicing Visualization
Visualizes d-dimensional functions using a $d \times d$ matrix of views, where each view displays a slice defined by a focus point $P$ [S33, unofficial]. Displays a matrix of views (e.g., 4 2D slices for 4D data) and allows the user to modify focus point $P$ coordinates on each slice [S33, unofficial]. Slices refresh interactively as the user drags the focus point [S33, unofficial]. A slice $S_{x,y}$ is defined by fixing other dimensions: $S_{x,y} = f(x, y, p_{vx}, p_{vy})$ [S33, unofficial].

### Channel Map Visualization
A static visualization technique that plots individual slices of a spectral cube to evaluate structures at a specific wavelength or velocity bin [S34]. Extracts a single slice along the spectral or velocity dimension of the cube and renders it statically rather than as an animated sequence [S34].

### Slice Range
Cuts away a part of the VolumeModel along the X-, Y-, or Z-axis to explore internal structure [S35]. The SliceRange property contains two boundaries, Min and Max, represented by three pointing float values (X, Y, Z) between 0.0 and 1.0 [S35].

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H)$ per slice, where $W, H$ are image dimensions [G].
*   **Sampling Cost:** $O(1)$ with trilinear interpolation [G].
*   **Memory Complexity:** $O(D_x \cdot D_y \cdot D_z)$ for the volume data, $O(W \cdot H)$ for the slice image [G].
*   **Performance:** GPU-based slicing is significantly faster than CPU-based reslicing for interactive navigation, as it offloads the coordinate transformation and texture sampling to the fragment shader [S13, unofficial][S14, unofficial].
*   **Strengths:** Provides high-resolution, artifact-free views of internal structures in specific planes.
*   **Limitations:** Does not show depth information outside the slice plane. MPR is orientation dependent and may introduce false-positive or false-negative stenoses [S16]. Anisotropic data (e.g., larger Z spacing) requires special care when creating slices in oblique planes [S23, unofficial].
*   **When to use:** When precise inspection of a specific plane is required, or when navigating through a volume to locate features [G].
*   **When not to use:** When the global context of the volume is needed, or when rendering complex internal structures with transparency (use [Blend Method](3390-blend-method.md) or [View-Aligned Slicing](870-view-aligned-slicing-with-3d-textures.md)) [G].

## Background
2D Volume Cross-Section Rendering, often referred to as Multi-Planar Reconstruction (MPR), originated in medical imaging to allow radiologists to view CT and MRI data in planes other than the acquisition plane (typically axial) [S5, unofficial][S29, unofficial]. Early implementations used CPU-based resampling of voxel data [S14, unofficial]. With the advent of GPU hardware, techniques evolved to use 3D textures and fragment shaders for real-time interactive slicing [S13, unofficial][S19, unofficial]. It is a fundamental tool in medical visualization software like ITK-SNAP, ParaView, and VTK-based viewers [S12, unofficial][S21][S22].

## Sources
[S1] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S3] dishitayadav/Visual-Computing-Project, https://github.com/dishitayadav/Visual-Computing-Project, fetched 2026-10-26 (unofficial)
[S4] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S5] Approach to CT Interpretation Part 2| Understanding MPR, MIP, MinIP and Volume rendering., https://www.youtube.com/watch?v=Rql5mPgSFCQ, fetched 2026-10-27 (unofficial)
[S6] Volume Rendering in Architecture: Overlapping and combining 3d voxel volume data with 3d building models, https://doi.org/10.52842/conf.ecaade.2012.1.719, fetched 2026-10-26
[S7] cjcamp16/sciviz-paraview, https://github.com/cjcamp16/sciviz-paraview, fetched 2026-10-26 (unofficial)
[S8] faviasono/raycastingrendering, https://github.com/faviasono/raycastingrendering, fetched 2026-10-26 (unofficial)
[S9] Pointifix/Vis2_Schott2010, https://github.com/Pointifix/Vis2_Schott2010, fetched 2026-10-26 (unofficial)
[S10] DoctorTone/MedicalViz, https://github.com/DoctorTone/MedicalViz, fetched 2026-10-27 (unofficial)
[S11] comedate/VolumeRendering, https://github.com/comedate/VolumeRendering, fetched 2026-10-27 (unofficial)
[S12] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S13] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
[S14] PeterC-DLS/webgl_volume_demo, https://github.com/PeterC-DLS/webgl_volume_demo, fetched 2026-10-27 (unofficial)
[S15] urielfederez/Volume-Data-Visualization, https://github.com/urielfederez/Volume-Data-Visualization, fetched 2026-10-27 (unofficial)
[S16] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S17] VStudio - A Framework for Interactive Volume Visualization, https://www.cg.tuwien.ac.at/courses/Visualisierung/2008-2009/Beispiel1/Hausmair/index.html, fetched 2026-10-27
[S18] Volume rendering - Mixed Reality | Microsoft Learn, https://learn.microsoft.com/en-us/windows/mixed-reality/develop/native/volume-rendering, fetched 2026-10-27
[S19] Isosurfaces and slicing on the animated field, pages 19/20, https://github.com/sarmatas00/engine-bench/pull/18, fetched 2026-10-28 (unofficial)
[S20] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S21] 4. Displaying data — ParaView Documentation 5.8.1 documentation, https://docs.paraview.org/en/v5.9.1/UsersGuide/displayingData.html, fetched 2026-10-29
[S22] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S23] Volume slicing – Bioimage Analysis Training Resources, https://neubias.github.io/training-resources/volume_slicing/index.html, fetched 2026-10-29 (unofficial)
[S24] Volume Renderer with VTK - yuta-hi, https://github.com/yuta-hi/volume-renderer, fetched 2026-10-29 (unofficial)
[S25] Volume Rendering in Unity3D - Speaker Deck, https://speakerdeck.com/mlavik1/volume-rendering-in-unity3d, fetched 2026-10-30 (unofficial)
[S26] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
[S27] Appendix A. Volume Rendering Examples, https://techpubs.jurassic.nl/library/manuals/3000/007-3720-002/sgi_html/apa.html, fetched 2026-10-30
[S28] ボリュームデータの可視化技術の説明 | TomoShop - 高性能次 ..., https://www.ikeda-shoponline.com/ctsoft/technical_information/volume_visual/, fetched 2026-10-30
[S29] Трехмерная реконструкция томографических изображений ..., https://tomograf.ua/ru/reconstruction-of-three-dimensional-images/, fetched 2026-10-30 (unofficial)
[S30] Example-based volume illustrations, https://ieeexplore.ieee.org/abstract/document/1532854/, fetched 2026-10-31 (unofficial)
[S31] Tutorial on the Visualization of Volumetric Data Using tomviz, https://academic.oup.com/mt/article-abstract/26/1/12/6813505, fetched 2026-10-31
[S32] Inkjet printing-based volumetric display projecting multiple full-colour 2D patterns., https://doi.org/10.1038/srep46511, fetched 2026-10-26
[S33] A dedicated Compression Scheme for Large Multidimensional Functions Visualization, https://inria.hal.science/inria-00591076v1, fetched 2026-10-26 (unofficial)
[S34] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
[S35] VolumeModel | LightningChart .NET Docs, https://lightningchart.com/net-charts/docs/inDetail/volumetric-rendering/, fetched 2026-10-29
