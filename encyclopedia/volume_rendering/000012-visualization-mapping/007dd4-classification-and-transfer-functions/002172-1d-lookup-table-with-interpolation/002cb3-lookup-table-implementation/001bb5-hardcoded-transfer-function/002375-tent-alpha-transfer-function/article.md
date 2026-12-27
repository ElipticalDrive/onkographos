# Tent Alpha Transfer Function

Also called: FluoRender Transfer Function, Fluorescence Transfer Function, tent-based transfer function

## Overview
The Tent Alpha Transfer Function is a hardcoded 1D RGBA transfer texture generation method for fluorescence microscopy data that maps 8-bit scalar values to color and opacity using a tent-shaped alpha curve and gamma corrections [S1, unofficial]. It builds on the [Hardcoded Transfer Function](1098-hardcoded-transfer-function.md) by defining the color and opacity as a static array generated from a closed-form mathematical profile rather than a manually edited lookup table [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs**: `alpha0` (alpha at data value 0, typical 0), `peak` (data value where alpha reaches maximum), `dataGamma` (exponent controlling the rise/fall shape, typical 0.5), `alpha1` (alpha at data value 255, typical 255), `colorStr` (base hex color string applied to all data values), and optionally `finalGamma` (exponent applied to accumulated color during ray casting, typical 4.5) [S1, unofficial].
*   **Output**: A 256×1 RGBA texture where each entry corresponds to a data value 0–255 [S1, unofficial].

**Data Structures**
*   **Transfer Texture**: A 1D texture with width 256, height 1, format RGBA, and wrapping set to ClampToEdge for both S and T axes [S1, unofficial].
*   **Data Array**: A `Uint8Array` of length $4 \times 256 = 1024$ [S1, unofficial]. Indices $4i$ through $4i+3$ store R, G, B, A for data value $i$ [S1, unofficial]. Values are clamped to [0, 255] [S1, unofficial].

**Parameters and Typical Values**
*   `alpha0`: 0 [S1, unofficial].
*   `alpha1`: 255 [S1, unofficial].
*   `dataGamma`: 0.5 [S1, unofficial].
*   `peak`: User-defined integer determining the tent center [S1, unofficial].
*   `finalGamma`: 4.5 [S1, unofficial].
*   `watermark`: Optional verification value (0–255) stored in texture userData [S1, unofficial].

**Algorithm Steps**
1.  Initialize `data` as `Uint8Array(1024)` [S1, unofficial].
2.  Parse `colorStr` into RGB components $(r, g, b)$ as integers in [0, 255] [S1, unofficial].
3.  Loop $i$ from 0 to 255 [S1, unofficial].
4.  Calculate distance $d$: if $i < \text{peak}$, $d = \text{peak}$; else $d = 256 - \text{peak} - 1$ [S1, unofficial].
5.  Calculate normalized position $x$: if $i < \text{peak}$, $x = i$; else $x = 256 - i - 1$ [S1, unofficial].
6.  Calculate tent height $y$: $y = x / d$ [S1, unofficial].
7.  Apply data gamma: $y_{\text{Gamma}} = y^{1.0 / \text{dataGamma}}$ [S1, unofficial].
8.  Initialize base alpha: if $i < \text{peak}$, $\alpha_{\text{base}} = \text{alpha0}$; else $\alpha_{\text{base}} = \text{alpha1}$ [S1, unofficial].
9.  Update alpha: $\alpha = \alpha_{\text{base}} + y_{\text{Gamma}} \times (255 - \alpha_{\text{base}})$ [S1, unofficial].
10. Clamp $\alpha$ to [0, 255] using rounding and min/max [S1, unofficial].
11. Calculate extra alpha factor: $\alpha_{\text{norm}} = \alpha / 255.0$ [S1, unofficial].
12. Set RGBA values at index $4i$: $R = \text{round}(r \times \alpha_{\text{norm}})$, $G = \text{round}(g \times \alpha_{\text{norm}})$, $B = \text{round}(b \times \alpha_{\text{norm}})$, $A = \alpha$ [S1, unofficial].
13. Create texture from `data` with width 256, height 1, format RGBA, and mark as needing update [S1, unofficial].
14. Optionally attach `watermark` to `texture.userData.watermark` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def make_fluo_transfer_tex(alpha0, peak, data_gamma, alpha1, color_str):
    """
    Generates a 256x1 RGBA transfer texture for fluorescence data.
    """
    # 1. Parse Color: Convert hex string to RGB integers [0, 255]
    r = int(color_str[1:3], 16)
    g = int(color_str[3:5], 16)
    b = int(color_str[5:7], 16)

    # 2. Initialize Texture Data
    data = bytearray(1024)  # 256 * 4

    # 3. Iterate Data Values
    for i in range(256):
        # 4. Calculate Tent Geometry
        if i < peak:
            d = peak
            x = i
        else:
            d = 256 - peak - 1
            x = 256 - i - 1

        # Guard against division by zero; source notes warn of d=0 causing Infinity/NaN but do not explicitly check [S1, unofficial]
        if d == 0:
            y = 0.0
        else:
            y = x / d

        # 5. Apply Data Gamma
        y_gamma = y ** (1.0 / data_gamma)

        # 6. Calculate Alpha
        if i < peak:
            alpha_base = alpha0
        else:
            alpha_base = alpha1

        alpha = alpha_base + y_gamma * (255 - alpha_base)
        alpha = max(0, min(255, round(alpha)))

        # 7. Calculate Final RGBA
        extra_alpha = alpha / 255.0

        idx = i * 4
        data[idx] = max(0, min(255, round(r * extra_alpha)))
        data[idx + 1] = max(0, min(255, round(g * extra_alpha)))
        data[idx + 2] = max(0, min(255, round(b * extra_alpha)))
        data[idx + 3] = alpha

    # 8. Finalize Texture
    return {
        'data': bytes(data),
        'width': 256,
        'height': 1,
        'format': 'RGBA',
        'wrapping': 'ClampToEdge'
    }
```

**Edge Cases and Pitfalls**
*   **Division by Zero**: Occurs when `peak=0` or `peak=255`, causing $d=0$ or an incorrect tent shape [S1, unofficial]. The source notes warn about $d=0$ leading to `Infinity` or `NaN` in the $y$ calculation but do not explicitly check for it [S1, unofficial].
*   **Gamma Interpretation**: `dataGamma` is applied to the tent height before alpha blending, while `finalGamma` is applied to the accumulated color after ray casting/compositing [S1, unofficial].
*   **Alpha Modulation**: The color channels are multiplied by `alpha/255`, storing premultiplied alpha values [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ for texture generation (fixed 256 iterations) and $O(N)$ for ray casting, where $N$ is the number of samples along the ray [G].
*   **Memory Complexity**: $O(1)$ for the 1024-byte transfer texture [G].
*   **Performance**: `dataGamma` < 1 reduces visibility of low data values during ray casting to prevent them from overwhelming significant features [S1, unofficial]. `finalGamma` > 1 increases visibility of low data values after accumulation to preserve visual context [S1, unofficial].
*   **Strengths**: Matches VVD_Viewer by applying an extra factor of alpha to the color channels [S1, unofficial]. Reduces low-value noise during ray casting [S1, unofficial].
*   **Limitations**: Not given in the sources.
*   **When to Use**: Fluorescence microscopy data visualization where a parametric tent-shaped opacity profile is desired [S1, unofficial].
*   **When Not to Use**: Not given in the sources.

## Background
The method is based on FluoRender by Wan et al., published in the Proceedings of the 2012 IEEE Pacific Visualization Symposium [S1, unofficial]. It leverages 2D image space methods for 3D and 4D confocal microscopy data visualization in neurobiology research [S1, unofficial].

## Sources
[S1] JaneliaSciComp/web-vol-viewer, https://github.com/JaneliaSciComp/web-vol-viewer, fetched 2026-10-26 (unofficial)
