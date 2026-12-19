# Post-Processing Speckle/Hole Insertion

Also called: Bitmap Dithering for Uncertainty, Dithering uncertainty overlay, Hole rendering, Post-processing discontinuity, Speckle rendering

## Overview
Post-Processing Speckle/Hole Insertion modifies a standard volume rendering by overlaying a dithered bitmap of uncertainty values, creating black dots or "holes" to visually indicate regions where the data is unreliable [S1]. It distinguishes itself from direct uncertainty encoding by using discontinuity rather than transparency changes, allowing the viewer to retain the structural integrity of the primary data while clearly identifying error-prone areas [S1].

## How it works
**Inputs:**
1. $I_{\text{primary}}$: Color volume rendering of the primary field values [S1].
2. $I_{\text{uncertainty}}$: Gray-scale volume rendering of the uncertainty values [S1].
3. $S_{\text{scale}}$: Hole size multiplier (typically 4, as per source examples) [S1].

**Outputs:**
1. $I_{\text{composite}}$: Final image with holes or speckles in high-uncertainty regions [S1].

**Data Structures:**
* $I_{\text{primary}}$: RGB image, dimensions $W \times H$ [S1].
* $I_{\text{uncertainty}}$: Gray-scale image, dimensions $W \times H$ [S1].
* $I_{\text{bitmap}}$: Binary image, dimensions $W \times H$ with values 0 (black/hole) or 1 (white/transparent) [S1].

**Steps:**
1. Render $I_{\text{primary}}$ from the desired viewpoint [S1].
2. Render $I_{\text{uncertainty}}$ from the same viewpoint as a dedicated gray-scale image; converting a color volume rendering of the uncertainty field to gray-scale does not produce the desired effect [S1].
3. If $S_{\text{scale}} > 1$, sub-sample $I_{\text{uncertainty}}$ by a factor of $S_{\text{scale}}$ to create a low-resolution version $I_{\text{uncertainty\_low}}$ [S1].
4. Dither $I_{\text{uncertainty\_low}}$ into a binary bitmap $I_{\text{bitmap\_low}}$ with inverted values, where high uncertainty maps to black (0) and low uncertainty maps to white (1) [S1].
5. If $S_{\text{scale}} > 1$, up-sample $I_{\text{bitmap\_low}}$ back to the original resolution $W \times H$ to create $I_{\text{bitmap}}$ [S1].
6. Generate $I_{\text{composite}}$ by multiplying $I_{\text{primary}}$ and $I_{\text{bitmap}}$ pixel-by-pixel [S1].

**Formula:**
$$I_{\text{composite}}(x, y) = I_{\text{primary}}(x, y) \times I_{\text{bitmap}}(x, y)$$
for all $0 \le x < W, 0 \le y < H$, where $I_{\text{bitmap}}(x, y) \in \{0, 1\}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def post_process_holes(I_primary, I_uncertainty, scale_factor=1):
    """
    I_primary: list of lists of [R, G, B] floats, shape H x W
    I_uncertainty: list of lists of floats, shape H x W
    scale_factor: int, multiplier for hole size (e.g., 4)
    """
    H, W = len(I_uncertainty), len(I_uncertainty[0])

    # Step 3: Scale uncertainty if needed
    if scale_factor > 1:
        new_H, new_W = H // scale_factor, W // scale_factor
        I_unc_low = []
        for y in range(new_H):
            row = []
            for x in range(new_W):
                block_sum = 0.0
                for dy in range(scale_factor):
                    for dx in range(scale_factor):
                        block_sum += I_uncertainty[y * scale_factor + dy][x * scale_factor + dx]
                row.append(block_sum / (scale_factor * scale_factor))
            I_unc_low.append(row)
        I_uncertainty = I_unc_low
        H, W = new_H, new_W

    # Step 4: Dither and Invert
    bayer = [
        [ 0,  8,  2, 10],
        [12,  4, 14,  6],
        [ 3, 11,  1,  9],
        [15,  7, 13,  5]
    ]
    I_bitmap_low = []
    for y in range(H):
        row = []
        for x in range(W):
            threshold = bayer[y % 4][x % 4] / 15.0
            if I_uncertainty[y][x] > threshold:
                row.append(0.0)
            else:
                row.append(1.0)
        I_bitmap_low.append(row)

    # Step 5: Upscale if needed
    if scale_factor > 1:
        I_bitmap = []
        for y in range(H):
            for dy in range(scale_factor):
                row = []
                for x in range(W):
                    for dx in range(scale_factor):
                        row.append(I_bitmap_low[y][x])
                I_bitmap.append(row)
    else:
        I_bitmap = I_bitmap_low

    # Step 6: Composite
    I_composite = []
    for y in range(len(I_bitmap)):
        row = []
        for x in range(len(I_bitmap[0])):
            mask = I_bitmap[y][x]
            orig = I_primary[y][x]
            row.append([orig[0] * mask, orig[1] * mask, orig[2] * mask])
        I_composite.append(row)

    return I_composite
```

**Parameters:**
* **Hole Size Multiplier ($S_{\text{scale}}$):** The example uses a four-fold increase ($S_{\text{scale}}=4$) to make holes more apparent at a distance [S1].
* **Hole Color:** Black is recommended to match the background color, though the user may choose any color [S1].

**Edge Cases and Pitfalls:**
* **Blending at Distance:** Small holes may blend into the image, causing the volume rendering to appear darker in high-error regions, which can be misinterpreted as shading rather than uncertainty [S1]. This is mitigated by increasing hole size via sub-sampling [S1].
* **Incorrect Uncertainty Rendering:** Converting a color volume rendering of the uncertainty field to gray-scale does not produce the desired effect; a dedicated gray-scale volume rendering of the uncertainty values must be produced [S1].

## Operating characteristics
Not given in the sources.

## Background
This method was introduced in a 2001 paper on volume rendering data with uncertainty information as a post-processing approach to handle the soft quality of transparency-based rendering by introducing discontinuity [S1].

## Sources
[S1] Volume Rendering Data with Uncertainty Information, https://doi.org/10.2312/vissym/vissym01/243-252, fetched 2026-10-26
