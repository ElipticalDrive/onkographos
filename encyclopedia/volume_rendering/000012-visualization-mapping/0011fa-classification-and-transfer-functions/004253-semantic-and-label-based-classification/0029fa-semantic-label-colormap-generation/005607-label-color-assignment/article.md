# Label Color Assignment

Also called: Palette-based Label Color Mapping

## Overview
Label Color Assignment maps discrete semantic label IDs to specific RGB(A) color values for visualization [G]. It solves the problem of distinguishing distinct physical media or classes in a volume by assigning unique colors to each label ID [G]. It differs from continuous transfer function methods by using hard classification thresholds and a predefined palette, rather than gradient-based opacity/alpha mapping [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 2D or 3D array of integer label IDs (`label_array`), and a predefined palette/dictionary (`palette`) mapping label IDs to color and opacity information [S1, unofficial].
- Output: A 2D or 3D RGBA image array (`rgba_image`) where each voxel/pixel is colored according to its label ID [S1, unofficial].

**Data Structures:**
- `label_array`: Integer array of shape $(H, W)$ or $(D, H, W)$ [S1, unofficial].
- `palette`: Dictionary or list mapping label IDs to color tuples $(R, G, B)$ and opacity values, typically stored in $[0, 1]$ range [S1, unofficial].
- `rgba_image`: Unsigned integer array of shape $(H, W, 4)$ or $(D, H, W, 4)$, dtype `uint8` [S1, unofficial].

**Steps:**
1. Initialize `rgba_image` with zeros and dtype `uint8` [S1, unofficial].
2. For each unique label ID `lid` present in `label_array`:
   a. Retrieve the color tuple $C = (R, G, B)$ and opacity $\alpha$ from the palette entry for `lid` [S1, unofficial].
   b. Create a boolean mask $M$ where $M = (label\_array == lid)$ [S1, unofficial].
   c. Assign the color to the masked region, scaling to $[0, 255]$:
      $$ rgba\_image[M, 0] = \lfloor R \times 255 \rfloor $$
      $$ rgba\_image[M, 1] = \lfloor G \times 255 \rfloor $$
      $$ rgba\_image[M, 2] = \lfloor B \times 255 \rfloor $$
      $$ rgba\_image[M, 3] = \lfloor \alpha \times 255 \rfloor $$
      [G] If the palette stores values in $[0, 255]$, skip the multiplication by 255.
3. Return `rgba_image` [S1, unofficial].

**Parameters:**
- `palette`: Predefined mapping of label IDs to colors and opacities [S1, unofficial].
- `lid`: Label ID being processed [S1, unofficial].

**Edge Cases and Pitfalls:**
- Label ID 0: If label IDs start at 0, ensure the palette lookup handles it correctly or adjust indexing accordingly [G].
- Missing Labels: If a label ID is not in the palette, the mask assignment will fail or produce undefined colors; handle with a default color or skip [G].
- Precision: Use `uint8` for output to match standard image formats. Clamp values to $[0, 255]$ if palette values are not normalized [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assign_label_colors(label_array, palette):
    """
    Assigns colors from a palette to label IDs in a label array.
    
    Args:
        label_array: np.ndarray of int, shape (H, W) or (D, H, W).
        palette: dict mapping label IDs to {'color': (R, G, B), 'opacity': float} in [0, 1].
        
    Returns:
        np.ndarray of uint8, shape (H, W, 4) or (D, H, W, 4).
    """
    import numpy as np
    
    # Initialize output RGBA image
    rgba_image = np.zeros((*label_array.shape, 4), dtype=np.uint8)
    
    # Get unique labels
    unique_labels = np.unique(label_array)
    
    for lid in unique_labels:
        # Skip if label is not in palette or not visible
        if lid not in palette or not palette[lid].get('visible', True):
            continue
            
        # Get color and opacity from palette
        color = palette[lid]['color']
        opacity = palette[lid].get('opacity', 1.0)
        R, G, B = color
        
        # Create mask for current label
        mask = (label_array == lid)
        
        # Assign RGBA values (scaled to 0-255)
        rgba_image[mask, 0] = int(R * 255)
        rgba_image[mask, 1] = int(G * 255)
        rgba_image[mask, 2] = int(B * 255)
        rgba_image[mask, 3] = int(opacity * 255)
        
    return rgba_image
```

## Subtopics

### [VisC2D Color Coding](22532-visc2d-color-coding.md)
VisC2D Color Coding is a semantic label-based visualization method that maps scalar physical data (specifically pressure) to a fixed 256-color grayscale palette stored in Device Independent Bitmap (DIB) format. It solves the problem of visualizing explosion shock wave propagation by explicitly classifying distinct physical media (wall, air, shock wave) and assigning them unique color indices, where brightness correlates linearly with pressure magnitude. It differs from general transfer function methods by using hard classification thresholds for static media and a fixed linear segment mapping for the variable medium, rather than continuous opacity or gradient mapping.

### Material State Classification
Material State Classification computes material state labels based on gelation and required value thresholds [S2, unofficial]. It assigns state values (0-3) based on boolean conditions of `vial`, `target`, `above_gelation`, and `above_required` arrays [S2, unofficial].

#### Definition
Computes material state labels based on gelation and required value thresholds [S2, unofficial].

#### Steps
1. Compute `above_gelation` as the boolean array where `field >= 1.0` [S2, unofficial].
2. Compute `above_required` as the boolean array where `field >= required_value` [S2, unofficial].
3. Initialize `state` array with -1 of shape `field.shape` and dtype `int8` [S2, unofficial].
4. Set `state` to 0 where `vial` is true and `above_gelation` is false [S2, unofficial].
5. Set `state` to 1 where `target` is true, `above_gelation` is true, and `above_required` is false [S2, unofficial].
6. Set `state` to 2 where `target` is true and `above_required` is true [S2, unofficial].
7. Set `state` to 3 where `vial` is true, `target` is false, and `above_gelation` is true [S2, unofficial].

#### Parameters
- `field`: `np.ndarray`, field [S2, unofficial].
- `target`: bool array, target mask [S2, unofficial].
- `vial`: bool array, vial mask [S2, unofficial].
- `required_value`: float, required value [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels/pixels, as each voxel is visited once to assign a color [G].
- **Memory Complexity:** $O(N)$ for the output RGBA image. The palette size is constant and small [G].
- **Strengths:** Simple, fast, and deterministic. Ideal for discrete semantic data where distinct colors are needed for each class [G].
- **Limitations:** Does not provide smooth transitions between classes. Requires a predefined palette. Performance depends on the number of unique labels [G].
- **When to use:** When visualizing discrete semantic labels (e.g., tissue types, material states) and distinct colors are required for each class [G].
- **When not to use:** When smooth gradients or continuous opacity mapping is needed [G].

## Background
Label Color Assignment is a fundamental technique in volume visualization for mapping discrete semantic labels to visual properties [G]. It is widely implemented in visualization toolkits [G].

## Sources
[S1] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S2] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)
