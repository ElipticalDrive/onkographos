# Piecewise-Linear Classification

Also called: Local Classification, Piecewise Linear Channelwise Transfer Function, RGBA classification functions, Ramps, Syntactic Control

## Overview
Piecewise-Linear Classification is a local classification technique that maps voxel intensity and derived features (such as gradient magnitude) to RGBA optical properties using piecewise-linear functions, commonly called ramps [S2, unofficial][S3, unofficial]. It solves the problem of emphasizing specific data features by mapping scalar values to visual properties [S2, unofficial]. It is a specific instance of [Binary and Soft Classification](6229-binary-and-soft-classification.md) that relies on linear interpolation between user-defined keypoints [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar value $v$ representing voxel intensity, and optionally a derived feature $g$ such as gradient magnitude $\|\nabla f(\mathbf{x})\|$ [S2, unofficial]. The input domain is typically 1D per channel [S3, unofficial].
*   **Output:** A set of optical properties: Opacity $\alpha \in [0, 1]$ and Color $C = (r, g, b)$ [S2, unofficial].

**Data Structures:**
The transfer function is defined by keypoints [S3, unofficial]. For each output channel (Red, Green, Blue, Alpha), a pair of sorted 1D arrays is stored:
*   $x_p$: Tensor of shape $(C, K)$ containing sorted x-coordinates (input values) of the keypoints [S3, unofficial].
*   $y_p$: Tensor of shape $(C, K)$ containing y-coordinates (output values) at those keypoints [S3, unofficial].
*   $K$: The number of keypoints. The system supports any number of segments, though UIs may limit this (e.g., to three segments) [S2, unofficial].

**Numbered Steps:**
1.  **Define Keypoints:** The user specifies keypoints $(x_{p,i}, y_{p,i})$ for $i=0 \dots K-1$ [S3, unofficial]. By default, these are linear ramps representing 1:1 mappings, where high intensity maps to high opacity and white color [S1, unofficial].
2.  **Compute Opacity:** Opacity is computed by passing the intensity $v$ through an intensity ramp and the gradient magnitude $g$ through a gradient ramp, then multiplying the results [S2, unofficial].
    $$ \alpha = \text{Ramp}_{\alpha}(v) \times \text{Ramp}_{\alpha}(g) $$
3.  **Compute Color:** Color components are computed by passing the intensity $v$ through separate red, green, and blue ramp functions [S2, unofficial].
    $$ r = \text{Ramp}_{r}(v), \quad g = \text{Ramp}_{g}(v), \quad b = \text{Ramp}_{b}(v) $$
4.  **Evaluate Ramp Function:** For a given input $x$ and keypoints $x_p, y_p$, the output $y$ is determined by finding the segment containing $x$ and linearly interpolating [S3, unofficial]. Extrapolation beyond the first and last keypoints is handled by extending the first and last segments, respectively [S3, unofficial].

**Pseudocode:**
The following Python-like pseudocode implements the evaluation of a piecewise-linear channelwise transfer function for a batch of inputs [S3, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def piecewise_linear_channelwise(x, xp, yp):
    """
    Evaluate piecewise linear transfer functions channel-wise.
    
    Args:
        x: Input tensor of shape (B, C, H, W) or (B, C, D, H, W).
        xp: Tensor of shape (C, K) containing sorted x keypoints per channel.
        yp: Tensor of shape (C, K) containing y values per channel at keypoints.
        
    Returns:
        Output tensor of shape (B, C, H, W) or (B, C, D, H, W).
    """
    # 1. Reshape input to (B, C, N) where N is the product of spatial dimensions
    B, C, *spatial_dims = x.shape
    N = 1
    for s in spatial_dims:
        N *= s
    x_flat = x.reshape(B, C, N)
    
    # 2. Expand keypoints to match batch and spatial dimensions for broadcasting
    # xp, yp shape: (C, K) -> (B, C, K)
    xp = xp.unsqueeze(0).expand(B, -1, -1)
    yp = yp.unsqueeze(0).expand(B, -1, -1)
    
    # 3. Prepare x for segment comparison
    # x_unsq shape: (B, C, N, 1)
    x_unsq = x_flat.unsqueeze(-1)
    
    # 4. Create segment boundaries
    # xp_left shape: (B, C, 1, K-1)
    xp_left = xp.unsqueeze(2)[:, :, :, :-1]
    # xp_right shape: (B, C, 1, K-1)
    xp_right = xp.unsqueeze(2)[:, :, :, 1:]
    
    # 5. Create mask for segments where x_left <= x < x_right
    # mask shape: (B, C, N, K-1)
    mask = (x_unsq >= xp_left) & (x_unsq < xp_right)
    
    # 6. Handle cases where no segment is selected (x >= last keypoint)
    # none_selected shape: (B, C, N)
    none_selected = ~mask.any(dim=-1)
    
    # 7. Find segment index
    # idx shape: (B, C, N)
    idx = mask.argmax(dim=-1)
    
    # 8. Assign extrapolation indices: last segment for x >= last keypoint
    if none_selected.any():
        idx[none_selected] = xp.shape[-1] - 2  # K - 2
        
    # 9. Gather left and right x and y values for interpolation
    # gather_idx shape: (B, C, N, 1)
    gather_idx = idx.unsqueeze(-1)
    
    # xp_l, xp_r, yp_l, yp_r shape: (B, C, N, 1)
    xp_l = xp.gather(2, gather_idx)
    xp_r = xp.gather(2, gather_idx + 1)
    yp_l = yp.gather(2, gather_idx)
    yp_r = yp.gather(2, gather_idx + 1)
    
    # 10. Linear interpolation [G]
    # Avoid division by zero if xp_l == xp_r
    denom = xp_r - xp_l
    denom = torch.where(denom == 0, torch.ones_like(denom), denom)
    
    # t is the normalized position within the segment
    t = (x_unsq.squeeze(-1) - xp_l.squeeze(-1)) / denom
    
    # 11. Compute output
    y = yp_l.squeeze(-1) + t * (yp_r.squeeze(-1) - yp_l.squeeze(-1))
    
    # 12. Reshape back to original spatial dimensions
    return y.reshape(B, C, *spatial_dims)
```

**Parameters:**
*   **Keypoints ($x_p, y_p$):** User-defined. The UI typically allows interactive control over the center, width, and height of each ramp segment [S2, unofficial].
*   **Default Classification:** Linear ramps representing 1:1 mappings. High intensity objects appear white and nearly opaque [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Shape Validation:** If $x_p$ and $y_p$ do not have shape $(C, K)$, a `ValueError` is raised [S3, unofficial].
*   **Local Ambiguity:** Local classification fails when the region of interest has similar intensity and gradient to its background [S2, unofficial].
*   **Extrapolation:** Values outside the range of $x_p$ are extrapolated using the first or last segment [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Per-sample evaluation is proportional to the number of ramp segments [G]. The rendering pipeline uses an octtree to skip transparent regions, making traversal fast [S2, unofficial].
*   **Memory Complexity:** Storage scales linearly with the number of keypoints per channel and the volume resolution [G]. The octtree structure adds auxiliary memory for spatial acceleration [S2, unofficial].
*   **Strengths:** Allows rapid switching between classifiers with a single keystroke to compare views [S2, unofficial].
*   **Limitations:** Fails when the region of interest has similar intensity and gradient to its background [S2, unofficial].
*   **When to use:** CT data to distinguish skin and bone, or when rapid visual comparison of different feature mappings is required [S2, unofficial].
*   **When not to use:** MRI data or scenes where anatomically distinct regions share similar intensity and gradient profiles [S2, unofficial].

## Background
The technique was formalized in systems described in *Achieving Direct Volume Visualization with Interactive Semantic Region Selection*, which highlighted the use of ramps for opacity and color mapping [S2, unofficial]. Early implementations leveraged 3D texture mapping in hardware for display, converting volume intensity levels into RGBA format [S1, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA236718: Achieving Direct Volume Visualization with Interactive Semantic Region Selection, https://archive.org/details/DTIC_ADA236718, fetched 2026-10-26 (unofficial)
[S3] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
