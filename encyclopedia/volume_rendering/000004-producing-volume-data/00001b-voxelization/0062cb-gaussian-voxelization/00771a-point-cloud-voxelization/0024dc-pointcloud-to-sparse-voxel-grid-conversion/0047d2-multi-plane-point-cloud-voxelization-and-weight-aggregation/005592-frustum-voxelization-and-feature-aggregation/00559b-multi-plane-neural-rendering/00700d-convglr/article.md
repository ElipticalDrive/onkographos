# ConvGLR

Also called: Convolutional Global Latent Renderer, global latent neural rendering

## Overview
ConvGLR is a convolutional architecture for generalizable novel view synthesis that renders target views by operating on all camera rays jointly in a low-resolution latent space [S1, unofficial]. It solves the problem of grainy artifacts common in single-ray methods by learning a global rendering operator directly from a 5-dimensional Plane Sweep Volume (PSV) representation, rather than predicting radiance/density fields or layered representations [S1, unofficial]. Unlike its sibling [Multi-plane Neural Rendering](15529-multi-plane-neural-rendering.md), which uses a U-Net-like 3D CNN to predict multi-plane images, ConvGLR collapses the depth dimension progressively in a latent space to produce the final image without explicit alpha blending or volumetric integration [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $V$ input views, each of height $H$ and width $W$ with RGB channels, stacked into a 4D tensor $I \in \mathbb{R}^{V \times 3 \times H \times W}$ [S1, unofficial]. Camera parameters include intrinsic $K \in \mathbb{R}^{V \times 3 \times 3}$, rotation $R \in \mathbb{R}^{V \times 3 \times 3}$, and translation $t \in \mathbb{R}^{V \times 3 \times 1}$ [S1, unofficial]. Target view parameters are $K^*, R^*, t^*$ [S1, unofficial].
*   **Intermediate Representation:** A 5-dimensional Plane Sweep Volume (PSV) constructed by projecting input images onto a set of planes facing the target camera [S1, unofficial]. The PSV has dimensions $[batch, channels, height, width, DV]$ [S1, unofficial]. The PSV implicitly encodes epipolar geometry: mixing across epipolar lines uses the view dimension, mixing along epipolar lines uses the depth dimension, and mixing between light rays uses the height and width dimensions [S1, unofficial].
*   **Output:** A rendered target image $\tilde{I}^*$ of dimensions $[batch, C, H, W, 3]$ [S1, unofficial].

**Data Structures:**
The method operates on 5D tensors [S1, unofficial]. Memory efficiency is prioritized by using in-place viewing operations extensively and avoiding expensive reshape or transpose operations [S1, unofficial].

**Algorithm Steps:**
The method consists of four sequential steps: (1) Grouped PSV, (2) Multi-view matching, (3) Global latent rendering, and (4) Upsampling [S1, unofficial].

1.  **Grouped PSV:**
    *   Input: 5D PSV with dimensions $[batch, channels, height, width, DV]$ [S1, unofficial].
    *   Operation: Concatenate views [S1, unofficial].
    *   Output: Dimensions $[batch, 3V, H, W, DG]$ [S1, unofficial].

2.  **Multi-view Matching:**
    *   Input: Output from Step 1 [S1, unofficial].
    *   Operation: Apply a view convolution followed by 2 residual blocks (resblocks) [S1, unofficial].
    *   Output: Dimensions $[batch, 3GV, H, W, DG]$ [S1, unofficial].

3.  **Global Latent Rendering:**
    *   Input: Output from Step 2 [S1, unofficial].
    *   Operation: Apply a view convolution with stride 2, followed by 3 residual blocks [S1, unofficial]. This step progressively collapses the depth dimension [S1, unofficial].
    *   Output: Dimensions $[batch, 2C, H/2, W/2, DG/2]$ [S1, unofficial].
    *   *Implementation Note:* Two implementations exist for this step [S1, unofficial]. One uses shared weights over depths (using the batch dimension for parallel processing) [S1, unofficial]. The other uses specialized weights by moving depths to the channel dimension and using grouped convolutions [S1, unofficial]. No significant performance difference was observed between them [S1, unofficial].

4.  **Upsampling:**
    *   Input: Output from Step 3 [S1, unofficial].
    *   Operation: Apply a view convolution with stride 2, followed by 4 residual blocks [S1, unofficial].
    *   Output: Dimensions $[batch, 4C, H/4, W/4, DG/4]$ [S1, unofficial].
    *   *Final Upsampling:* Apply a view convolution, followed by 1 residual block, then nearest neighbor interpolation [S1, unofficial]. Output: $[batch, 4C, H/2, W/2, DG/16]$ [S1, unofficial].
    *   *Final Output:* Apply a view convolution, followed by 2 residual blocks, then nearest neighbor interpolation [S1, unofficial]. Output: $[batch, C, H, W, 3]$ [S1, unofficial].

**Shared Weights Implementation Structure (Global Latent Rendering):**
For the specialized weights implementation, the structure is as follows [S1, unofficial]:
*   Input: $[1, DG \times 4C, H/4, W/4]$ [S1, unofficial].
*   Block 1: 1 resblock ($DG/2$ groups) [S1, unofficial]. Output: $[1, DG/2 \times 4C, H/4, W/4]$ [S1, unofficial].
*   Block 2: 1 resblock ($DG/4$ groups) [S1, unofficial]. Output: $[1, DG/4 \times 4C, H/4, W/4]$ [S1, unofficial].
*   Block 3: 1 resblock ($DG/8$ groups) [S1, unofficial]. Output: $[1, DG/8 \times 4C, H/4, W/4]$ [S1, unofficial].
*   Block 4: 1 resblock ($DG/16$ groups) [S1, unofficial]. Output: $[1, DG/16 \times 4C, H/4, W/4]$ [S1, unofficial].
*   Final Block: 1 resblock [S1, unofficial]. Output: $[1, 4C, H/4, W/4]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvGLR(nn.Module):
    def __init__(self, V, G=1, C_base=64):
        super().__init__()
        self.V = V
        self.G = G
        self.C_base = C_base
        
        class ResBlock(nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
                self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
                self.relu = nn.ReLU(inplace=True)
            def forward(self, x):
                return self.relu(self.conv2(self.relu(self.conv1(x))) + x)

        # Step 2: Multi-view matching
        self.step2_conv = nn.Conv3d(3 * V, 3 * G * V, kernel_size=3, padding=1)
        self.step2_res1 = ResBlock(3 * G * V)
        self.step2_res2 = ResBlock(3 * G * V)

        # Step 3: Global latent rendering
        self.step3_conv = nn.Conv3d(3 * G * V, 2 * C_base, kernel_size=3, stride=2, padding=1)
        self.step3_res1 = ResBlock(2 * C_base)
        self.step3_res2 = ResBlock(2 * C_base)
        self.step3_res3 = ResBlock(2 * C_base)

        # Step 4: Upsampling
        self.step4_conv = nn.Conv3d(2 * C_base, 4 * C_base, kernel_size=3, stride=2, padding=1)
        self.step4_res1 = ResBlock(4 * C_base)
        self.step4_res2 = ResBlock(4 * C_base)
        self.step4_res3 = ResBlock(4 * C_base)
        self.step4_res4 = ResBlock(4 * C_base)

        # Final Upsampling
        self.final_up_conv = nn.Conv3d(4 * C_base, 4 * C_base, kernel_size=3, padding=1)
        self.final_up_res = ResBlock(4 * C_base)

        # Final Output
        self.final_out_conv = nn.Conv3d(4 * C_base, C_base, kernel_size=3, padding=1)
        self.final_out_res1 = ResBlock(C_base)
        self.final_out_res2 = ResBlock(C_base)
        self.final_rgb_conv = nn.Conv3d(C_base, 3, kernel_size=1)

    def forward(self, psv):
        # Input PSV shape: [B, C_in, H, W, D] -> Permute to [B, C_in, D, H, W] for Conv3d
        x = psv.permute(0, 1, 4, 2, 3)
        
        # Step 1: Grouped PSV - concatenate views along channel dimension to [B, 3V, D, H, W]
        # (Implementation depends on specific PSV construction pipeline)
        
        # Step 2: Multi-view matching
        x = self.step2_conv(x)
        x = self.step2_res1(x)
        x = self.step2_res2(x)

        # Step 3: Global latent rendering
        x = self.step3_conv(x)
        x = self.step3_res1(x)
        x = self.step3_res2(x)
        x = self.step3_res3(x)

        # Step 4: Upsampling
        x = self.step4_conv(x)
        x = self.step4_res1(x)
        x = self.step4_res2(x)
        x = self.step4_res3(x)
        x = self.step4_res4(x)

        # Final Upsampling
        x = self.final_up_conv(x)
        x = self.final_up_res(x)
        # Depth reduced to DG/16 as per evidence [S1, unofficial]
        # Nearest neighbor interpolation doubles spatial dimensions H/4->H/2, W/4->W/2
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode='nearest')

        # Final Output
        x = self.final_out_conv(x)
        x = self.final_out_res1(x)
        x = self.final_out_res2(x)
        x = self.final_rgb_conv(x)
        # Nearest neighbor interpolation doubles spatial dimensions H/2->H, W/2->W
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode='nearest')

        # Permute back to [B, C, H, W, 3]
        x = x.permute(0, 1, 3, 4, 2)
        return x
```

**Parameters:**
*   $V$: Number of input views [S1, unofficial].
*   $H, W$: Height and width of input images [S1, unofficial].
*   $D$: Number of depth planes in the PSV [S1, unofficial].
*   $C$: Base channel count for the network [S1, unofficial].
*   Typical values are not explicitly given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Memory efficiency is prioritized by using in-place viewing operations [S1, unofficial]. Care must be taken to avoid out-of-memory errors with large batch sizes or high-resolution PSVs [S1, unofficial].
*   **Implementation Variants:** Two implementations exist for the global latent rendering step: shared weights over depths (using the batch dimension for parallel processing) and specialized weights (moving depths to the channel dimension and using grouped convolutions) [S1, unofficial]. No significant performance difference was observed between them [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources, but the method emphasizes memory efficiency through in-place operations [S1, unofficial].
*   **Measured Performance:** Evaluated on DTU, RealForward Facing, Spaces, and ILSH datasets under sparse and generalizable setups [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Renders all camera rays jointly, avoiding grainy artifacts common in single-ray methods like GPNR and LFNR [S1, unofficial]. Does not require explicit volumetric rendering or layered representations like MPI [S1, unofficial].
*   **Limitations:** Relies on the quality of the PSV construction [S1, unofficial]. Performance may degrade if the scene geometry is complex and the depth sampling is insufficient [S1, unofficial].

## Background
ConvGLR was introduced in the paper "Global Latent Neural Rendering" [S1, unofficial]. It addresses the limitations of scene-specific methods and generalizable methods that treat target images as collections of independent pixels [S1, unofficial]. The method builds on the understanding that Plane Sweep Volumes (PSVs) implicitly encode epipolar geometry, allowing for efficient convolutional operations across views, depth, and spatial dimensions [S1, unofficial]. It is used in the context of generalizable novel view synthesis, competing with methods like GPNR, LFNR, RegNeRF, GeoNeRF, and MPI [S1, unofficial].

## Sources
[S1] Global Latent Neural Rendering, https://cvpr.thecvf.com/virtual/2024/poster/30744, fetched 2026-10-30 (unofficial)
