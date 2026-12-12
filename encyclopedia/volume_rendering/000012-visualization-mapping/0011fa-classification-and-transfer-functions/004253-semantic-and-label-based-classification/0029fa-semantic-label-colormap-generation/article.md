# Semantic Label Colormap Generation

Also called: Deterministic HSV Colormap for Labels, Label-based Colormap Generation

## Overview
This method maps discrete semantic label identifiers to deterministic RGB color values, solving the problem of visually distinguishing distinct physical media or classes in a volume or image [G]. It sets itself apart from continuous transfer function methods by using hard classification thresholds and a predefined palette for known classes, while employing a deterministic hash-based algorithm for arbitrary unseen labels, thereby preventing "color bleeding" between distinct semantic regions [G]. Unlike [Categorical Color Maps](7160-categorical-color-maps.md) which may rely on user-selected palettes, this approach guarantees unique, reproducible colors for any integer ID without external configuration [G].

## How it works
**Inputs:**
- A 2D label image (or volume slice) containing integer class IDs [S1, unofficial].
- A predefined dictionary `_LABEL_COLORS` mapping specific known class IDs to RGB tuples [S1, unofficial].
- Saturation ($s$) and Value ($v$) parameters for unknown classes [S1, unofficial].

**Outputs:**
- An RGB color image of the same spatial dimensions as the input label image [S1, unofficial].
- Pixels corresponding to known classes are colored according to `_LABEL_COLORS` [S1, unofficial].
- Pixels corresponding to unknown (unseen) classes are colored using a deterministic HSV-to-RGB conversion [S1, unofficial].
- Invalid or background pixels (if masked) are set to black $(0,0,0)$ or a designated NaN color [G].

**Data Structures:**
- `_LABEL_COLORS`: A dictionary mapping integer keys (e.g., 0–9) to 3-tuple RGB values with components in $[0, 255]$. The source defines: 0:(0,0,0), 1:(128,128,128), 2:(179,41,41), 3:(50,142,50), 4:(40,90,190), 5:(220,160,30), 6:(130,60,180), 7:(60,180,180), 8:(220,80,160), 9:(180,180,40) [S1, unofficial].
- `label_image`: Array of shape $(H, W)$ with integer dtype [S1, unofficial].
- `color_image`: Array of shape $(H, W, 3)$ with dtype `uint8` [S1, unofficial].

**Parameters:**
- $s$ (Saturation): Fixed at $0.7$ for unknown classes [S1, unofficial].
- $v$ (Value): Fixed at $0.9$ for unknown classes [S1, unofficial].

**Algorithm Steps:**
1. Initialize `color_image` as an array of zeros with shape $(H, W, 3)$ and dtype `uint8` [S1, unofficial].
2. Iterate through each entry $(id, rgb)$ in `_LABEL_COLORS`: create a boolean mask `mask` where `label_image == id`, and assign `rgb` to `color_image[mask]` [S1, unofficial].
3. Identify all unique class IDs present in `label_image` [S1, unofficial].
4. Determine the set of "unknown" IDs: those present in `label_image` but not in `_LABEL_COLORS`, using `np.isin` [S1, unofficial].
5. For each unknown ID $uid$:
   a. Compute the hue $h$ in degrees using the deterministic formula: $h = (uid \times 47 + 13) \pmod{360}$ [S1, unofficial].
   b. Convert HSV $(h, s, v)$ to RGB $(r, g, b)$ using the following steps:
      i. Normalize hue: $h' = h / 60.0$.
      ii. Compute chroma: $c = v \times s$.
      iii. Compute intermediate value: $x = c \times (1 - |h' \pmod 2 - 1|)$ [S1, unofficial].
      iv. Compute match value: $m = v - c$ [S1, unofficial].
      v. Determine $(r', g', b')$ based on the integer part of $h'$:
         - If $0 \le h' < 1$: $(r', g', b') = (c, x, 0)$ [S1, unofficial].
         - If $1 \le h' < 2$: $(r', g', b') = (x, c, 0)$ [S1, unofficial].
         - If $2 \le h' < 3$: $(r', g', b') = (0, c, x)$ [S1, unofficial].
         - If $3 \le h' < 4$: $(r', g', b') = (0, x, c)$ [S1, unofficial].
         - If $4 \le h' < 5$: $(r', g', b') = (x, 0, c)$ [S1, unofficial].
         - If $5 \le h' < 6$: $(r', g', b') = (c, 0, x)$ [S1, unofficial].
      vi. Scale to $[0, 255]$ and add $m$: $r = \text{round}((r' + m) \times 255)$, $g = \text{round}((g' + m) \times 255)$, $b = \text{round}((b' + m) \times 255)$ [G].
   c. Assign $(r, g, b)$ to all pixels in `color_image` where `label_image == uid` [S1, unofficial].
6. (Optional) Apply a mask for invalid/background regions, setting them to $(0, 0, 0)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def semantic_label_colormap(label_image, label_colors, s=0.7, v=0.9):
    """
    Map label IDs to RGB colors.
    
    Args:
        label_image: np.ndarray of shape (H, W), integer dtype.
        label_colors: dict mapping int ID to (r, g, b) tuple in [0, 255].
        s: Saturation for unknown classes.
        v: Value for unknown classes.
        
    Returns:
        color_image: np.ndarray of shape (H, W, 3), dtype uint8.
    """
    H, W = label_image.shape
    color_image = np.zeros((H, W, 3), dtype=np.uint8)
    
    known_ids = set(label_colors.keys())
    
    # 1. Assign known colors
    for uid, rgb in label_colors.items():
        mask = (label_image == uid)
        color_image[mask] = rgb
        
    # 2. Identify unknown IDs using np.isin
    unique_ids = np.unique(label_image)
    unknown_ids = unique_ids[~np.isin(unique_ids, known_ids)]
    
    # 3. Assign deterministic colors to unknown IDs
    for uid in unknown_ids:
        mask = (label_image == uid)
        
        # Deterministic hue
        h = (uid * 47 + 13) % 360
        
        # HSV to RGB conversion
        h_prime = h / 60.0
        c = v * s
        x = c * (1 - abs(h_prime % 2 - 1))
        m = v - c
        
        # Determine RGB components based on hue sector
        sector = int(h_prime) % 6
        if sector == 0:
            r_prime, g_prime, b_prime = c, x, 0
        elif sector == 1:
            r_prime, g_prime, b_prime = x, c, 0
        elif sector == 2:
            r_prime, g_prime, b_prime = 0, c, x
        elif sector == 3:
            r_prime, g_prime, b_prime = 0, x, c
        elif sector == 4:
            r_prime, g_prime, b_prime = x, 0, c
        elif sector == 5:
            r_prime, g_prime, b_prime = c, 0, x
            
        # Scale to 0-255
        r = int(round((r_prime + m) * 255))
        g = int(round((g_prime + m) * 255))
        b = int(round((b_prime + m) * 255))
        
        # Clamp to valid range
        r = max(0, min(255, r))
        g = max(0, min(255, g))
        b = max(0, min(255, b))
        
        color_image[mask] = (r, g, b)
        
    return color_image
```

**Edge Cases and Pitfalls:**
- **Precision:** The HSV-to-RGB conversion involves floating-point arithmetic; rounding errors should be handled by clamping final values to $[0, 255]$ [G].
- **Boundaries:** If `label_image` contains negative IDs, the hash function $(uid \times 47 + 13) \pmod{360}$ may produce unexpected hues depending on language-specific modulo behavior for negative numbers [G].
- **Degenerate Input:** If `label_image` is empty, the output is a black image [G].

## Subtopics

### [SN-SVM Color and Opacity Assignment](7427-sn-svm-color-and-opacity-assignment.md)
A method for assigning color (Hue, Saturation, Value) and opacity to voxel groups identified by SN-SVM classification, designed to enhance visual aesthetics, contrast, and boundary details without ad-hoc user input. It sets itself apart from standard transfer function mapping by deriving opacity and hue variation directly from local gradient magnitudes and global spatial variance, rather than relying on scalar value thresholds or user-defined curves. Unlike [Label Color Assignment](15610-label-color-assignment.md), which may assign static colors, this method modulates hue and opacity dynamically based on geometric features within each classified group.

### [Label Color Assignment](15610-label-color-assignment.md)
Label Color Assignment maps discrete semantic label IDs to specific RGB(A) color values for visualization [G]. It solves the problem of distinguishing distinct physical media or classes in a volume by assigning unique colors to each label ID [G]. It differs from continuous transfer function methods by using hard classification thresholds and a predefined palette, rather than gradient-based opacity/alpha mapping.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of pixels/voxels, as each pixel is visited a constant number of times (once for known lookup, once for unknown hash) [G].
- **Memory Complexity:** $O(N)$ for the output image. The lookup table `_LABEL_COLORS` is $O(K)$ where $K$ is the number of known classes, which is typically small [G].
- **Strengths:** Deterministic and reproducible colors for any integer ID; no user interaction required for unseen classes; fast execution due to simple arithmetic and lookup [G].
- **Limitations:** Colors for unknown classes are arbitrary and may not be perceptually distinct from each other or from known classes; no semantic meaning is conveyed by the color of unknown classes beyond uniqueness [G].
- **When to use:** When visualizing segmentation results or labeled volumes where class IDs are known and fixed, but some labels may be missing from the predefined palette [G].
- **When not to use:** When perceptual uniformity or semantic color coding (e.g., red for danger) is critical for all classes, including unseen ones [G].

## Background
The method is described in a multi-view 2D rendering pipeline implementation [S1, unofficial]. It provides a robust fallback for rendering label images where not all classes can be predefined, ensuring that every voxel has a valid color representation [G].

## Sources
[S1] Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, https://github.com/Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, fetched 2026-10-28 (unofficial)
