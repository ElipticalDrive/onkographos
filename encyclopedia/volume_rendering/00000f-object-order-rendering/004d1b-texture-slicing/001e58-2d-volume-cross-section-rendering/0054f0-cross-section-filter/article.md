# Cross Section Filter

Also called: Cross-Section Rendering, Reslicing, Single-Slice Rendering, Single Slice Visualization

## Overview
The Cross Section Filter extracts a 2D plane orthogonal to a volume axis (or an arbitrary orientation) and visualizes the scalar field on this plane using a color code [S1, unofficial][S2][S3, unofficial]. It produces a 2-D visualization of a 1-voxel thick slice of the volume data, orthogonal to an axis or parallel to the view plane [S2]. It provides an obscure representation of the external structure of the data but does not provide a full 3D rendering [S4, unofficial].

## How it works
**Inputs:**
- `volume`: A 3D scalar array of shape $(D, H, W)$ or $(X, Y, Z)$ [G].
- `axis`: The axis orthogonal to the slice plane ('x', 'y', or 'z') [S3, unofficial].
- `xyz`: Tuple of indices defining the slice position along the chosen axis [S3, unofficial].
- `level`, `window`: Window/level parameters for intensity mapping [S3, unofficial].
- `invert`: Boolean flag to invert the grayscale output [S3, unofficial].
- `layers` (optional): List of segmentation masks, opacities, and colors to overlay [S3, unofficial].

**Outputs:**
- `rgb`: A 2D RGB image array of shape $(H, W, 3)$ representing the slice [S3, unofficial].

**Data Structures:**
- The volume data is stored as a contiguous 3D array [G].
- The output `rgb` array is contiguous in memory to facilitate display [S3, unofficial].

**Steps:**
1. **Extract Plane:** Extract the 2D plane from the 3D volume data using the specified axis and coordinates [S3, unofficial].
   $$ plane = \text{slice\_array}(volume.data, axis, xyz) $$
2. **Window/Level Mapping:** Calculate the grayscale intensity for each voxel in the extracted plane [S3, unofficial].
   $$ grey = \text{clip}\left( \frac{plane - (level - window / 2)}{window} \times 255, 0, 255 \right) $$
   If `invert` is true:
   $$ grey = 255 - grey $$
   Convert `grey` to `uint8` [S3, unofficial].
3. **Color Conversion:** Convert the single-channel grayscale array to RGB by repeating the channel three times [S3, unofficial].
   $$ rgb = \text{np.repeat}(grey[:, :, \text{None}], 3, \text{axis}=2) $$
4. **Clipping and Transparency (Optional):**
   - **Half-Volume Clipping:** Enable clipping to hide half of the volume beyond the cross-section surface [S5]. This is typically implemented by masking voxels on one side of the slice plane [G].
   - **Low Value Transparency:** Make part of the cross-section transparent below a critical value by checking 'Clip low value' [S5]. Voxels with intensity below the threshold are set to fully transparent [S5].
   - **Variable Width Transition (Antialiasing):** For arbitrarily thick slices or non-axis-aligned cuts, set opacity of voxels within the slice to fully opaque and voxels outside to fully transparent. Apply a variable width transition region between inside and outside, making voxels in the transition translucent for antialiasing [S6, unofficial].
5. **Overlay Segmentation Layers (Optional):** For each visible layer, extract its 2D mask slice [S3, unofficial]. Calculate alpha:
   $$ \alpha = layer.opacity \times 0.55 $$
   Update RGB pixels where mask is true using the blend equation [S3, unofficial]:
   $$ rgb_{new} = rgb_{old} \times (1 - \alpha) + color_{layer} \times \alpha $$
   Cast result to `uint8` [S3, unofficial].
6. **Rendering:** Render the pixel color $I(\mathbf{u})$ using only the single sample $s_i$ at the intersection point [S2]. The function $f = f_a = f_b$ determines the sampling location by calculating the intersection between the ray $\mathcal{R}_p$ and the geometry information given by user via the configuration of $U = U_a = U_b$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cross_section_filter(volume, axis, xyz, level=100, window=400, invert=False, layers=None):
    """
    Extracts and renders a 2D cross-section from a 3D volume.
    
    Args:
        volume: 3D numpy array (D, H, W) or (X, Y, Z).
        axis: 'x', 'y', or 'z'.
        xyz: Tuple of indices (i, j, k) for the slice position.
        level: Window level.
        window: Window width.
        invert: Boolean to invert grayscale.
        layers: List of dicts with keys 'mask', 'opacity', 'color'.
        
    Returns:
        rgb: 2D numpy array (H, W, 3) uint8.
    """
    # 1. Extract Plane
    if axis == 'z':
        plane = volume[:, :, xyz[2]]
    elif axis == 'y':
        plane = volume[:, xyz[1], :]
    elif axis == 'x':
        plane = volume[xyz[0], :, :]
    else:
        raise ValueError("Axis must be 'x', 'y', or 'z'")

    # 2. Window/Level Mapping
    grey = (plane - (level - window / 2)) / window * 255
    grey = np.clip(grey, 0, 255)
    
    if invert:
        grey = 255 - grey
        
    grey = grey.astype(np.uint8)

    # 3. Color Conversion
    rgb = np.repeat(grey[:, :, np.newaxis], 3, axis=2)

    # 4. Clipping/Transparency (Simplified for axis-aligned)
    # Half-volume clipping masks voxels on one side of the plane [G].
    # 'Clip low value' sets voxels below a threshold to fully transparent [S5].
    # Variable width transition for antialiasing is applied for thick/arbitrary cuts [S6, unofficial].

    # 5. Overlay Segmentation Layers
    if layers:
        for layer in layers:
            mask = layer['mask']
            opacity = layer['opacity']
            color = layer['color']
            
            # Extract mask slice
            if axis == 'z':
                layer_mask = mask[:, :, xyz[2]]
            elif axis == 'y':
                layer_mask = mask[:, xyz[1], :]
            elif axis == 'x':
                layer_mask = mask[xyz[0], :, :]
            
            # Calculate alpha
            alpha = opacity * 0.55
            
            # Blend
            layer_rgb = np.full_like(rgb, color, dtype=np.float32)
            mask_bool = layer_mask.astype(bool)
            rgb[mask_bool] = (rgb[mask_bool] * (1 - alpha) + layer_rgb[mask_bool] * alpha).astype(np.uint8)
            
    # 6. Ensure contiguous memory
    rgb = np.ascontiguousarray(rgb)
    
    return rgb
```

## Subtopics

### [Three-faced Image Filter](15359-three-faced-image-filter.md)
The Three-faced Image Filter extracts and renders three orthogonal 2D cross-sections (xy, xz, and yz planes) from a 3D scalar volume array simultaneously. It provides a simultaneous view of internal volume structure without requiring full 3D raycasting. It differs from single-slice methods by displaying all three cross-sections at once.

### Data Rotate Filter
Rotates the data itself within the volume, not just the databox [S5]. This is necessary because cross-sectional images can only be made across x, y, z axes [S5]. If data is not aligned with the axes, this filter rotates the data itself to ensure proper cross-sectional extraction [S5]. It works only in preview; filtered data must be exported to new .df3 files for PovRay rendering [S5].

### Isopycnic Layer Slicing
A feature allowing users to "dive" down to any isopycnic layer, examining slices of any dimensions [S8, unofficial]. Users can select specific isopycnic layers (e.g., layers 2 and 13) for examination [S8, unofficial]. Slices can be examined in various orientations (XZ, YZ) using transfer functions to build custom color maps [S8, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of pixels in the 2D slice [G]. Extraction is a direct memory access operation [G].
- **Memory Complexity:** $O(N)$ for the output image [G]. The input volume must reside in memory.
- **Performance:** Very fast for interactive zooming and panning [Parent]. However, implementation for very large data volumes (hundreds of gigabytes) can become complex to manage in memory [S1, unofficial].
- **Strengths:** Simple to implement, provides clear 2D visualization of internal structures, allows interactive manipulation [Parent][G].
- **Limitations:** Does not provide a full 3D rendering or representation of external structure [S4, unofficial]. Obscure representation of the external structure [S4, unofficial].
- **When to use:** When analyzing internal structures in specific planes (e.g., medical imaging slices) or when performance is critical [G].
- **When not to use:** When 3D context or surface visualization is required [G].

## Background
The method originates from the need to visualize volumetric data by extracting planar sections, a technique widely used in medical imaging (CT, MRI) for multi-planar reformatting (MPR) [S6, unofficial][S7]. The classification of section visualization as an indirect method is subject to discussion depending on the implementation mode [S1, unofficial]. The technique is often implemented using cutting planes where $a=b$, restricting the sampling interval to a single point [S2].

## Sources
[S1] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S2] Visualizing inner structures in multimodal volume data, https://doi.org/10.1109/sibgra.2002.1167123, fetched 2026-10-27
[S3] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
[S4] Llama version of Voxel Compression, https://www.flyriver.com/l/voxel-compression, fetched 2026-10-27 (unofficial)
[S5] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29
[S6] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
[S7] ボリュームデータの可視化技術の説明 | TomoShop - 高性能次 ..., https://www.ikeda-shoponline.com/ctsoft/technical_information/volume_visual/, fetched 2026-10-30
[S8] "Volume Rendering with Animation of Gulf Stream Currents", http://web.eng.ucsd.edu/~jschulze/publications/Ehrens2005.pdf, fetched 2026-10-29 (unofficial)
