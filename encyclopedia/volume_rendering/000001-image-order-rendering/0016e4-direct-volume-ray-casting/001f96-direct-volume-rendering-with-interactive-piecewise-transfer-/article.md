# Direct Volume Rendering with Interactive Piecewise Transfer Function

Also called: DirectVolRendering1, Front-to-Back Ray Casting with Transfer Functions, InteractiveDirectVolRendering

## Overview
This method is a CPU-based direct volume rendering technique that maps scalar voxel values to RGBA colors using a user-defined, piecewise linear transfer function, then composites the resulting 3D volume along rays using front-to-back alpha blending [S1, unofficial]. It distinguishes itself from optimized implementations by performing transfer function application and compositing in two separate passes: first creating a 4D RGBA volume, then compositing [S1, unofficial]. This separation allows for interactive adjustment of transfer function parameters (thresholds and opacities) via a graphical user interface, where changes trigger a re-evaluation of the RGBA volume before final compositing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume `vol` of shape $(D, H, W)$, where $D$ is depth (slices), $H$ is height, and $W$ is width [S1, unofficial].
*   **Input:** Transfer function parameters: five threshold values $l_1, l_2, l_3, l_4$ and five opacity values $\alpha_1, \alpha_2, \alpha_3, \alpha_4, \alpha_5$ [S1, unofficial].
*   **Input (Alternative):** External files defining color transfer functions (`rgbScaler`) and opacity transfer functions (`opacityScaler`) [S2, unofficial].
*   **Output:** A 2D image `res` of shape $(H, W, 4)$ representing the final RGBA result [S1, unofficial].

**Data Structures:**
*   `vol`: Input numpy array of shape $(D, H, W)$ [S1, unofficial].
*   `fres`: Intermediate 4D RGBA volume of shape $(D, 4, H, W)$ storing pre-classified voxel colors and opacities [S1, unofficial].
*   `ps`: Accumulator array for compositing, initialized to zeros. In the reference implementation, it is treated as shape $(4, H, W)$ during iteration, despite initialization code suggesting $(H, W, D)$ or similar; the logic relies on `ps[0:3, :, :]` access [S1, unofficial].
*   `rgbScaler`: Array of size $N = C_N/4$, where each row $i$ stores `[scalar, R, G, B]` [S2, unofficial].
*   `opacityScaler`: Array of size $M = O_N/2$, where each row $i$ stores `[scalar, opacity]` [S2, unofficial].

**Steps:**

1.  **Normalization:** Normalize the input volume `vol` to the 8-bit integer range $[0, 255]$. Calculate $x_{max} = \max(\text{vol})$ and $x_{min} = \min(\text{vol})$. Apply the formula:
    $$ \text{vol} = \text{round}\left( 255 \cdot \frac{\text{vol} - x_{min}}{x_{max} - x_{min} + 10^{-15}} \right) $$
    The epsilon $10^{-15}$ prevents division by zero if the volume has constant values [S1, unofficial].

2.  **Transfer Function Application (Classification):**
    For each slice $i$ from $0$ to $D-1$:
    *   Initialize temporary arrays `res1`, `res2`, `res3`, `res4` (R, G, B, A channels) of shape $(H, W)$ to zero [S1, unofficial].
    *   Let $v = \text{vol}[i, :, :]$.
    *   Apply boolean masking to assign RGBA values based on thresholds $l_1, l_2, l_3, l_4$ and opacities $\alpha_1, \dots, \alpha_5$:
        *   If $v < l_1$: $R=0, G=0, B=0, A=\alpha_1$
        *   If $l_1 \le v < l_2$: $R=0, G=0, B=255, A=\alpha_2$
        *   If $l_2 \le v < l_3$: $R=0, G=255, B=0, A=\alpha_3$
        *   If $l_3 \le v < l_4$: $R=255, G=0, B=0, A=\alpha_4$
        *   If $v \ge l_4$: $R=127, G=0, B=127, A=\alpha_5$
    *   Store results in `fres[i, 0, :, :]` (R), `fres[i, 1, :, :]` (G), `fres[i, 2, :, :]` (B), `fres[i, 3, :, :]` (A) [S1, unofficial].

    *Note: An alternative implementation [S2, unofficial] reads external files for `rgbScaler` and `opacityScaler`. For a given scalar value, it finds the interval $[s_i, s_{i+1}]$ and linearly interpolates the RGB components and opacity independently using the formula $result = \alpha \cdot b + (1-\alpha) \cdot a$, where $\alpha = \frac{val - s_i}{s_{i+1} - s_i}$ [S2, unofficial].*

3.  **Compositing (Integration):**
    *   Initialize `ps` (previous sample) as an array of zeros. Based on the indexing `ps[0:3, :, :]`, it must support shape $(4, H, W)$ [S1, unofficial].
    *   Initialize `tmp_res` similarly to `ps` [S1, unofficial].
    *   Iterate $i$ from $0$ to $D-1$:
        *   Get current slice $s = \text{fres}[i, :, :, :]$ (shape $4 \times H \times W$) [S1, unofficial].
        *   Update `tmp_res` RGB channels:
            $$ \text{tmp\_res}[0:3, :, :] = \text{ps}[0:3, :, :] + (1 - \text{ps}[3, :, :]) \cdot s[3, :, :] \cdot s[0:3, :, :] $$
        *   Update `tmp_res` Alpha channel:
            $$ \text{tmp\_res}[3, :, :] = \text{ps}[3, :, :] + (1 - \text{ps}[3, :, :]) \cdot s[3, :, :] $$
        *   Set `ps = tmp_res` [S1, unofficial].
    *   This implements the front-to-back volume rendering equation iteratively [S1, S2, unofficial].

4.  **Final Output:**
    *   Initialize `res` of shape $(H, W, D)$? No, the code initializes `res = np.zeros([dim[2], dim[3], dim[1]])` where `dim` is from `trans_vol` $(D, 4, H, W)$. So `dim[2]=H`, `dim[3]=W`, `dim[1]=4`. Wait, `dim[1]` is 4. The code says `res[:, :, 3] = ...`. This implies `res` is $(H, W, 4)$? The source code snippet `res = np.zeros([dim[2], dim[3], dim[1]])` creates shape $(H, W, 4)$.
    *   Copy `ps` to `res`. Specifically, `res` is filled from `tmp_res` (which is `ps`) [S1, unofficial].
    *   Invert the alpha channel:
        $$ \text{res}[:, :, 3] = 1 - \text{res}[:, :, 3] $$
        This inversion suggests the output represents transparency or background visibility rather than accumulated opacity [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def normalize_volume(vol):
    """Normalize volume to 0-255 range."""
    xmax = np.max(vol)
    xmin = np.min(vol)
    # Prevent division by zero
    vol = np.round(255 * (vol - xmin) / (xmax - xmin + 1e-15))
    return vol

def apply_transfer_function(vol, l1, l2, l3, l4, alpha1, alpha2, alpha3, alpha4, alpha5):
    """
    Apply piecewise transfer function to volume.
    vol: shape (D, H, W)
    Returns: fres shape (D, 4, H, W)
    """
    dim = np.shape(vol)
    D, H, W = dim
    fres = np.zeros((D, 4, H, W))
    
    for i in range(D):
        v = vol[i, :, :]
        
        # Initialize channels
        R = np.zeros((H, W))
        G = np.zeros((H, W))
        B = np.zeros((H, W))
        A = np.zeros((H, W))
        
        # Masking logic
        # v < l1
        mask1 = v < l1
        R[mask1] = 0
        G[mask1] = 0
        B[mask1] = 0
        A[mask1] = alpha1
        
        # l1 <= v < l2
        mask2 = (v >= l1) & (v < l2)
        R[mask2] = 0
        G[mask2] = 0
        B[mask2] = 255
        A[mask2] = alpha2
        
        # l2 <= v < l3
        mask3 = (v >= l2) & (v < l3)
        R[mask3] = 0
        G[mask3] = 255
        B[mask3] = 0
        A[mask3] = alpha3
        
        # l3 <= v < l4
        mask4 = (v >= l3) & (v < l4)
        R[mask4] = 255
        G[mask4] = 0
        B[mask4] = 0
        A[mask4] = alpha4
        
        # v >= l4
        mask5 = v >= l4
        R[mask5] = 127
        G[mask5] = 0
        B[mask5] = 127
        A[mask5] = alpha5
        
        fres[i, 0, :, :] = R
        fres[i, 1, :, :] = G
        fres[i, 2, :, :] = B
        fres[i, 3, :, :] = A
        
    return fres

def composite_volume(trans_vol):
    """
    Front-to-back compositing.
    trans_vol: shape (D, 4, H, W)
    Returns: res shape (H, W, 4)
    """
    dim = np.shape(trans_vol)
    D, _, H, W = dim
    
    # Initialize accumulator ps as (4, H, W) based on indexing ps[0:3, :, :]
    ps = np.zeros((4, H, W))
    tmp_res = np.zeros((4, H, W))
    
    for i in range(D):
        s = trans_vol[i, :, :, :] # Shape (4, H, W)
        
        # Update RGB
        # tmp_res[0:3, :, :] = ps[0:3, :, :] + (1 - ps[3, :, :]) * s[3, :, :] * s[0:3, :, :]
        # Note: s[0:3, :, :] contains R, G, B. s[3, :, :] contains A.
        # The formula in source: s[3, :, :] * s[0:3, :, :]
        # This implies s[0:3] are not normalized 0-1? Source uses 0-255 for color.
        # Standard VR assumes 0-1. The source code does not normalize color to 0-1.
        # However, the formula C_new = C_old + (1-A_old)*A_curr*C_curr works if C is in same scale.
        # If C is 0-255, result is 0-255.
        
        alpha_prev = ps[3, :, :]
        alpha_curr = s[3, :, :]
        color_curr = s[0:3, :, :]
        
        tmp_res[0:3, :, :] = ps[0:3, :, :] + (1.0 - alpha_prev) * alpha_curr * color_curr
        tmp_res[3, :, :] = alpha_prev + (1.0 - alpha_prev) * alpha_curr
        
        ps = tmp_res.copy()
        
    # Reshape to (H, W, 4)
    # ps is (4, H, W). We want (H, W, 4).
    res = np.zeros((H, W, 4))
    res[:, :, 0] = ps[0, :, :]
    res[:, :, 1] = ps[1, :, :]
    res[:, :, 2] = ps[2, :, :]
    res[:, :, 3] = ps[3, :, :]
    
    # Invert alpha
    res[:, :, 3] = 1.0 - res[:, :, 3]
    
    return res

def render(vol, l1, l2, l3, l4, alpha1, alpha2, alpha3, alpha4, alpha5):
    vol_norm = normalize_volume(vol)
    fres = apply_transfer_function(vol_norm, l1, l2, l3, l4, alpha1, alpha2, alpha3, alpha4, alpha5)
    res = composite_volume(fres)
    return res
```

**Parameters:**
*   $l_1, l_2, l_3, l_4$: Threshold values defining the boundaries of the 5 intervals. Must satisfy $0 \le l_1 < l_2 < l_3 < l_4 \le \max(\text{vol})$ [S1, unofficial].
*   $\alpha_1, \dots, \alpha_5$: Opacity values for the respective intervals [S1, unofficial].
*   `stepsize`: Distance between sample points along the ray (used in alternative implementations [S2, unofficial]). Not given in the sources for the primary Python implementation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** Normalization uses an epsilon ($10^{-15}$) to handle constant volumes [S1, unofficial].
*   **Threshold Ordering:** The transfer function logic assumes $l_1 < l_2 < l_3 < l_4$. Interactive UIs enforce this by clamping values (e.g., if $x_{m1} < x_{m2}$, $x_{m1}$ is set to $x_{m2} - 0.01 \cdot x_{max}$) [S1, unofficial].
*   **Data Type Scaling:** The source code uses 0-255 for color values in compositing without normalizing to 0-1. This results in output color values potentially exceeding 1.0 if not handled by the viewer [S1, unofficial].
*   **Alpha Inversion:** The final alpha channel is inverted ($1 - \alpha$). This is non-standard for direct volume rendering which typically outputs accumulated opacity. This may indicate the output is intended as a transparency mask or for specific blending with a background [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(D \cdot H \cdot W)$ for transfer function application and $O(D \cdot H \cdot W)$ for compositing, where $D, H, W$ are volume dimensions. Total linear with respect to the number of voxels [S1, unofficial].
*   **Memory Complexity:** Requires storage for the input volume, the intermediate 4D RGBA volume ($4 \cdot D \cdot H \cdot W$), and the output image. The two-pass approach doubles memory usage compared to single-pass ray casting [S1, unofficial].
*   **Performance:** The Python implementation is CPU-based and not optimized for performance. It is intended for educational purposes to understand the algorithm [S1, unofficial].
*   **Strengths:** Simple implementation; interactive adjustment of transfer functions is straightforward due to the separation of classification and compositing [S1, unofficial].
*   **Limitations:** High memory consumption due to intermediate RGBA volume; slow execution speed on CPU; non-standard alpha inversion; color values not normalized to 0-1 [S1, unofficial].
*   **When to use:** Educational demonstrations, interactive prototyping of transfer functions where performance is not critical [S1, unofficial].
*   **When not to use:** Production rendering, large datasets, or real-time applications [S1, unofficial].

## Background
This method originates from a GitHub repository by Dakai Zhou, intended as a demo of user-interactive volume rendering using ray casting in Python [S1, unofficial]. It was developed to help users understand the algorithm from scratch without relying on image processing packages [S1, unofficial]. The implementation uses MR images as input, though it notes that CT images are more suitable for volume rendering [S1, unofficial].

## Sources
[S1] DakaiZhou/Volume-Rendering, https://github.com/DakaiZhou/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S2] rishit-AI/parallel-volume-rendering-with-binary-swap, https://github.com/rishit-AI/parallel-volume-rendering-with-binary-swap, fetched 2026-10-27 (unofficial)
