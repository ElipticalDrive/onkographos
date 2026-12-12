# Iterative Color Matching

Also called: Affine Color Alignment, Color Correction, Color matching, Iterative Color Correction, Least-squares affine transform

## Overview
Iterative Color Matching is an algorithm that warps the colors of an input image to match those of a reference image by iteratively solving for a quadratic color transformation using least-squares estimation [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. It specifically handles non-linear color transformations and pixel clipping (saturation) by maintaining a mask of unsaturated pixels that is updated in each iteration [S1, unofficial][S3, unofficial][S5, unofficial]. Unlike simple affine alignment which assumes a linear relationship and ignores saturation effects, this method accounts for the non-linearity introduced by clipping by re-estimating the transform only on pixels that remain within the valid range after each update [S3, unofficial][S5, unofficial]. It is used in post-processing pipelines for neural rendering and Gaussian Splatting to correct color discrepancies between rendered outputs and ground truth or reference images [S1, unofficial][S2][S3, unofficial][S4, unofficial][S5, unofficial].

## How it works
**Inputs and Outputs**
- **Input:** `img` (input image tensor, shape $H \times W \times C$), `ref` (reference image tensor, shape $H \times W \times C$), `num_iters` (integer, number of iterations), `eps` (float, clipping threshold) [S3, unofficial][S4, unofficial][S5, unofficial]. Both images are assumed to be in the range $[0, 1]$ [S4, unofficial].
- **Output:** `corrected_img` (warped image tensor, shape $H \times W \times C$).

**Data Structures**
- `img_mat`: 2D matrix of shape $(-1, C)$, where $-1$ is the flattened spatial dimension ($H \times W$) and $C$ is the number of channels [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
- `ref_mat`: 2D matrix of shape $(-1, C)$, same layout as `img_mat` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
- `a_mat`: Left-hand side matrix of shape $(-1, N_{features})$, where $N_{features}$ is the number of quadratic, linear, and bias terms [S3, unofficial][S4, unofficial].
- `warp`: Transformation matrix of shape $(N_{features}, C)$, containing the solved coefficients for each output channel [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
- `mask`: Boolean matrix of shape $(-1, C)$, indicating valid (unclipped) pixels for the current iteration [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].

**Parameters**
- `num_iters`: Number of least-squares iterations. Default is 5 [S3, unofficial][S4, unofficial][S5, unofficial].
- `eps`: Threshold to determine unclipped pixels. A pixel value $z$ is considered unclipped if $eps \le z \le 1 - eps$ [S3, unofficial][S5, unofficial]. Default is $0.5/255$ [S3, unofficial][S4, unofficial][S5, unofficial].

**Steps**
1. Reshape `img` and `ref` into matrices `img_mat` and `ref_mat` of shape $(-1, C)$ [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
2. Define a helper function `is_unclipped(z)` which returns a boolean mask where $z \ge eps$ and $z \le 1 - eps$ [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
3. Initialize `mask0` as `is_unclipped(img_mat)` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. This mask identifies pixels in the original input that are not saturated [S1, unofficial][S3, unofficial].
4. Loop `num_iters` times:
    a. Construct `a_mat` by concatenating terms along the last dimension:
        - Quadratic terms: For each channel $c$, compute $img\_mat[:, c:(c+1)] \times img\_mat[:, c:]$ [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
        - Linear terms: Append `img_mat` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
        - Bias terms: Append a column of ones, `torch.ones_like(img_mat[:, :1])` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
    b. Initialize an empty list `warp` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
    c. For each output channel $c$ from $0$ to $C-1$:
        i. Set `b` as `ref_mat[:, c]` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
        ii. Compute the current validity mask: `mask = mask0[:, c] & is_unclipped(img_mat[:, c]) & is_unclipped(b)` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. This ensures only pixels that were originally unclipped, remain unclipped in the current estimate, and have unclipped reference values are used [S3, unofficial][S5, unofficial].
        iii. Create masked matrices `ma_mat` and `mb` by replacing invalid rows/elements with zeros using `torch.where(mask[:, None], a_mat, torch.zeros_like(a_mat))` and `torch.where(mask, b, torch.zeros_like(b))` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
        iv. Solve for the warp coefficients `w` using least squares: `w = torch.linalg.lstsq(ma_mat, mb, rcond=-1)[0]` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
        v. Assert that `w` contains finite values [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
        vi. Append `w` to `warp` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
    d. Stack the `warp` list into a matrix of shape $(N_{features}, C)$ [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
    e. Update `img_mat` by applying the warp: `img_mat = torch.clip(torch.matmul(a_mat, warp), 0, 1)` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. This applies the quadratic transformation and clips the result to $[0, 1]$ [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
5. Reshape `img_mat` back to the original shape of `img` and return as `corrected_img` [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def iterative_color_matching(img: torch.Tensor, ref: torch.Tensor, num_iters: int = 5, eps: float = 0.5 / 255) -> torch.Tensor:
    """
    Warps input image colors to match reference image using iterative least-squares quadratic color matching.
    
    Args:
        img: Input image tensor of shape (H, W, C) in range [0, 1].
        ref: Reference image tensor of shape (H, W, C) in range [0, 1].
        num_iters: Number of iterations for color matching.
        eps: Clipping threshold for unclipped pixels.
        
    Returns:
        Corrected image tensor of shape (H, W, C).
    """
    if img.shape[-1] != ref.shape[-1]:
        raise ValueError(f"img's {img.shape[-1]} and ref's {ref.shape[-1]} channels must match")
    
    num_channels = img.shape[-1]
    img_mat = img.reshape([-1, num_channels])
    ref_mat = ref.reshape([-1, num_channels])

    def is_unclipped(z: torch.Tensor) -> torch.Tensor:
        """Returns boolean mask for pixels within [eps, 1-eps]."""
        return (z >= eps) & (z <= 1 - eps)

    # Initialize mask with unclipped pixels from the original input
    mask0 = is_unclipped(img_mat)
    
    for _ in range(num_iters):
        # Construct the left hand side matrix (a_mat) with quadratic expansion
        a_mat_components = []
        for c in range(num_channels):
            # Quadratic term: img_c * img_c' for all c' >= c
            # Note: The source code iterates c and multiplies img_mat[:, c:(c+1)] by img_mat[:, c:]
            # This creates terms like img_c*img_c, img_c*img_{c+1}, ..., img_c*img_{C-1}
            a_mat_components.append(img_mat[:, c : (c + 1)] * img_mat[:, c:])
        
        # Linear term
        a_mat_components.append(img_mat)
        
        # Bias term
        a_mat_components.append(torch.ones_like(img_mat[:, :1]))
        
        a_mat = torch.cat(a_mat_components, dim=-1)
        
        warp = []
        for c in range(num_channels):
            # Construct the right hand side vector (b) from reference image
            b = ref_mat[:, c]
            
            # Determine valid pixels:
            # 1. Must have been unclipped in the original input (mask0)
            # 2. Must be unclipped in the current img_mat estimate
            # 3. Must be unclipped in the reference image b
            mask = mask0[:, c] & is_unclipped(img_mat[:, c]) & is_unclipped(b)
            
            # Mask out invalid rows/elements for least squares
            ma_mat = torch.where(mask[:, None], a_mat, torch.zeros_like(a_mat))
            mb = torch.where(mask, b, torch.zeros_like(b))
            
            # Solve least squares
            w = torch.linalg.lstsq(ma_mat, mb, rcond=-1)[0]
            
            # Ensure solution is valid
            assert torch.all(torch.isfinite(w))
            
            warp.append(w)
        
        # Stack warp coefficients into a matrix
        warp = torch.stack(warp, dim=-1)
        
        # Apply the warp and clip to [0, 1]
        img_mat = torch.clip(torch.matmul(a_mat, warp), 0, 1)
        
    # Reshape back to original image dimensions
    corrected_img = torch.reshape(img_mat, img.shape)
    return corrected_img
```

**Edge Cases and Pitfalls**
- **Saturated Pixels:** Pixels clipped at 0 or 1 in the input or current estimate are masked out during least squares solving to prevent distortion [S3, unofficial][S5, unofficial]. If all pixels are saturated, the mask will be empty, leading to a degenerate least-squares problem [G]. The implementation relies on `mask0` to retain some valid pixels if possible [S1, unofficial][S3, unofficial].
- **Precision:** The solution `w` must be finite. If `lstsq` returns NaN or Inf, the assertion will fail [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. This can happen if the masked `a_mat` is rank-deficient or all zeros [G].
- **Channel Mismatch:** The input and reference images must have the same number of channels [S4, unofficial].
- **Range Assumption:** The algorithm assumes input and reference images are in the range $[0, 1]$ [S4, unofficial]. Values outside this range may lead to incorrect clipping behavior [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Handles non-linear color transformations and clipping effectively by iteratively refining the transform based on unsaturated pixels [S1, unofficial][S3, unofficial][S5, unofficial]. Simple to implement using standard linear algebra libraries [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
- **Limitations:** Assumes a quadratic relationship between input and reference colors [G]. Performance degrades if many pixels are saturated, as the effective number of constraints decreases [S5, unofficial].
- **When to use:** When color matching between rendered images and ground truth/reference images is needed, especially in scenarios where clipping or saturation is present [S1, unofficial][S2][S3, unofficial][S4, unofficial][S5, unofficial].
- **When not to use:** Not given in the sources.

## Background
Iterative Color Matching is used in the context of neural rendering and Gaussian Splatting post-processing [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. It appears in projects like Difix3D, AnySplat, GS-Scale, and mrGSplat [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. The method is related to affine color alignment, which is discussed in the context of "NeRF in the Dark" for handling noisy raw images [S2]. In "NeRF in the Dark", affine alignment is solved directly in raw Bayer space for all methods but SID and LDR NeRF, and in tonemapped sRGB space for SID and LDR NeRF [S2]. The iterative quadratic extension handles non-linearities and clipping more robustly than simple affine alignment [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. The specific iterative least-squares approach with quadratic expansion is detailed in the source code of the mentioned repositories [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].

## Sources
[S1] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S2] NeRF in the Dark: High Dynamic Range View Synthesis from Noisy Raw Images, https://doi.org/10.1109/cvpr52688.2022.01571, fetched 2026-10-26
[S3] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)
[S4] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
[S5] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
