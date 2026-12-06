# 3DGS Implementation on Gaian

Also called: 3D Gaussian Splatting on Gaian

## Overview
This method implements the 3D Gaussian Splatting (3DGS) algorithm using Gaian’s programming abstractions for point-based differentiable rendering [S1, unofficial]. It solves the problem of training large-scale 3D Gaussian representations across multiple GPUs by partitioning the point cloud and rendering views, setting itself apart from single-GPU teaching references by explicitly exposing distributed communication patterns for culling results and splat states [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** point cloud shard $PC_k$ stored on GPU $k$, and a batch of training views [S1, unofficial].
*   **Output:** updated point cloud parameters $PC_k$ after one training iteration [S1, unofficial].

**Data Structures:**
The point cloud $PC$ contains $S$ points with the following tensor layouts [S1, unofficial]:
*   `PC.xyz`: Shape $(S, 3)$, 3D position of center.
*   `PC.scale`: Shape $(S, 3)$, scale along each axis.
*   `PC.rot`: Shape $(S, 4)$, rotation of Gaussian ellipse.
*   `PC.opacity`: Shape $(S, 1)$, opacity.
*   `PC.sh`: Shape $(S, 48)$, spherical harmonic coefficients for view-dependent color.

**Numbered Steps:**
The training iteration proceeds as follows [S1, unofficial]:
1. Loop over batch views $v$ [S1, unofficial].
2. Call `pts_culling(v.view, PC_k)` to get `infrustum_ids[v]_k` [S1, unofficial].
3. Count $C[v]_k = \text{len}(\text{infrustum\_ids}[v]_k)$ [S1, unofficial].
4. Call `pts_splatting(v.view, PC_k, infrustum_ids[v]_k)` to get $SP[v]_k$ [S1, unofficial].
5. All-gather $C[\cdot]_k$ from all GPUs to form access pattern tensor $A$ [S1, unofficial].
6. Assign images to GPUs via `AssignImages(A)` to get $W[v]$ [S1, unofficial].
7. All-to-all transfer $SP[v]_k$ from GPU $k$ to GPU $W[v]$ [S1, unofficial].
8. Loop over views $v$ assigned to GPU $k$ (i.e., $W[v]=k$) [S1, unofficial].
9. Render image using `image_render` and compute loss $loss_v$ against target image [S1, unofficial].
10. Backward Pass: compute image gradient $G_{image} = \text{loss\_fn.backward}(loss_v)$ [S1, unofficial].
11. Compute splat gradient $G_{SP}[v]_k = \text{image\_render.backward}(v, G_{image})$ [S1, unofficial].
12. Reverse all-to-all transfer of $G_{SP}[v]_i$ from GPU $i=W[v]$ to GPU $k$ [S1, unofficial].
13. Initialize $G_{PC_k}$ as zero tensors [S1, unofficial].
14. Loop over all views $v$ in batch, accumulate gradients: $G_{PC_k} += \text{pts\_splatting.backward}(v, G_{SP_k}[v], \text{infrustum\_ids}[v]_k)$ [S1, unofficial].
15. Update $PC_k$ using `AdamUpdate(PC_k, G_PC_k)` [S1, unofficial].

**Pseudocode:**
The following Python-like pseudocode represents Algorithm 1 from the source [S1, unofficial]. Omitted distributed operations are marked with comments [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import gaian

class GaussianSplatting3D(gaian.PBDRProgram):
    # Point cloud attributes on GPU k
    # PC.xyz: (S, 3), PC.scale: (S, 3), PC.rot: (S, 4)
    # PC.opacity: (S, 1), PC.sh: (S, 48)
    def __init__(self, PC_k):
        self.PC_k = PC_k

    @torch.no_grad()
    def pts_culling(self, view, PC):
        # Compute bounding ellipses for each Gaussian
        ellipses = self.ComputeBoundEllipse(PC.xyz, PC.scale, PC.rot)
        # Test intersection with camera frustum
        isect_mask = self.TestIntersectEllipse(ellipses, view.frustum)
        # Return indices where mask is true
        return torch.nonzero(isect_mask).squeeze(dim=1)

    def pts_splatting(self, view, PC, infrustum_ids):
        SP = gaian.EmptyViewDependentSplats()
        # Project 3D Gaussians to 2D splats
        SP.xy, SP.scale, SP.rot, SP.depth = self.Project3DGSTo2D(
            view.pose, PC.xyz[infrustum_ids], PC.scale[infrustum_ids], PC.rot[infrustum_ids]
        )
        # Compute view-dependent color from SH coefficients
        SP.color = self.ComputeColorGivenView(view.pose, PC.sh[infrustum_ids])
        return SP

    def forward(self, batch):
        infrustum_ids = {}
        C = {}
        SP = {}
        for v in batch:
            infrustum_ids[v] = self.pts_culling(v.view, self.PC_k)
            C[v] = len(infrustum_ids[v])
            SP[v] = self.pts_splatting(v.view, self.PC_k, infrustum_ids[v])

        # [G] All-gather C[·]_k from all GPUs to form access pattern tensor A
        # A = all_gather(C)
        # [G] Assign images to GPUs via AssignImages(A) to get W[v]
        # W = AssignImages(A)
        # [G] All-to-all transfer SP[v]_k from GPU k to GPU W[v]
        # SP_k = all_to_all(SP, W)

        loss_total = 0
        for v in batch:
            if W[v] == self.current_gpu_id():
                # [G] Render image from splat state
                # image = image_render(v.view, SP_k[v])
                # [G] Compute loss against target image
                # loss_v = loss_fn(image, v.image)
                # loss_total += loss_v
        return loss_total

    def backward(self, batch, W):
        G_SP = {}
        for v in batch:
            if W[v] == self.current_gpu_id():
                # [G] Compute image gradient from loss
                # G_image = loss_fn.backward(loss_v)
                # [G] Compute splat gradient from image render
                # G_SP[v] = image_render.backward(v, G_image)

        # [G] Reverse all-to-all transfer of G_SP[v]_i from GPU i=W[v] to GPU k
        # G_SP_k = all_to_all_reverse(G_SP, W)

        # Initialize G_PC_k as zero tensors
        G_PC_k = torch.zeros_like(self.PC_k)
        # Accumulate gradients for all views in batch
        for v in batch:
            G_PC_k += self.pts_splatting_backward(v, G_SP_k[v], infrustum_ids[v])

        # [G] Update PC_k using Adam optimizer
        # self.PC_k = AdamUpdate(self.PC_k, G_PC_k)
```

**Formulas and Parameters:**
*   **Bounding Ellipse:** Each Gaussian is approximated by a 3D bounding ellipse computed from position, scale, and rotation [S1, unofficial].
*   **Color Computation:** View-dependent color is computed from spherical harmonic coefficients and the view pose [S1, unofficial]. The specific SH evaluation formula is omitted in the source but follows standard 3DGS conventions [S1, unofficial].
*   **Parameters:** The SH tensor shape is $(S, 48)$ [S1, unofficial]. Typical training hyperparameters are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Culling Variant:** The bounding ellipse can be replaced with a bounding sphere for simplicity, which increases false positives [S1, unofficial]. Conversely, a tighter bounding ellipse can be calculated according to reference [28] to restrict the bound to the higher-density region of each Gaussian, reducing the number of in-frustum points [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Scaling:** The method scales with the number of GPUs $N$ by partitioning both the model state (data parallelism) and the rendering computation (image parallelism) [S1, unofficial].
*   **Strengths:** The modular design allows easy substitution of culling and splatting implementations for different PBDR algorithms [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].

## Background
This implementation is part of the Gaian framework for scaling point-based differentiable rendering [S1, unofficial]. It is based on the 3D Gaussian Splatting algorithm [40] [S1, unofficial]. The specific workflow is presented as Algorithm 1 in the Gaian paper [S1, unofficial].

## Sources
[S1] Scaling Point-based Differentiable Rendering for Large-scale Reconstruction, https://doi.org/10.48550/arxiv.2512.20017, fetched 2026-10-26 (unofficial)
