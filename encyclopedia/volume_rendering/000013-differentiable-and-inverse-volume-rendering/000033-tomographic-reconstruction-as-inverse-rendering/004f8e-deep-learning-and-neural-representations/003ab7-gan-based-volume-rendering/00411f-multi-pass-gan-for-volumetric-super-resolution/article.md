# Multi-pass GAN for Volumetric Super-Resolution
Also called: Multi-pass GAN (Werhahn et al.), Physics-informed Multi-pass GAN

## Overview
A physics-informed super-resolution method that decomposes volumetric upscaling into orthogonal 2D slice passes via a multi-pass GAN, incorporating governing equation constraints directly into the training objective to ensure physical consistency [S1, unofficial]. It distinguishes itself from full 3D convolutional approaches by avoiding their memory costs, enabling high-resolution inference (e.g., $512^3$) from low-resolution inputs (e.g., $64^3$) within seconds [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Low-resolution volumetric data (e.g., $64^3$ scalar fields representing smoke density or velocity) [S1, unofficial].
*   **Output:** High-resolution volumetric data (e.g., $512^3$) that satisfies physical governing equations [S1, unofficial].

**Data Structures**
*   **Generators:** Two distinct generator networks operating on orthogonal 2D slices: $G_{XY}$ processes XY-plane slices and $G_{YZ}$ processes YZ-plane slices [S1, unofficial].
*   **Discriminator:** A standard GAN discriminator evaluates the realism of the generated volumes; specific architectural details are not provided in the sources [S1, unofficial].
*   **Physics Constraints:** Terms derived from governing partial differential equations (PDEs) relevant to the target fluid dynamics are incorporated into the training objective [S1, unofficial].

**Numbered Steps**
1.  **Decomposition:** The 3D volume is decomposed into a set of orthogonal 2D slices along the XY and YZ planes [S1, unofficial].
2.  **First Pass (XY Upscaling):** The first generator, $G_{XY}$, upscales the XY-plane slices from low resolution to high resolution [S1, unofficial].
3.  **Second Pass (YZ Refinement):** The second generator, $G_{YZ}$, refines the YZ-plane slices to capture vertical and depth features [S1, unofficial].
4.  **Physics-Informed Training:** The training objective combines standard adversarial losses with physics-informed constraints that enforce satisfaction of governing physical equations [S1, unofficial].
5.  **Progressive Growing:** The method employs progressive growing with curriculum learning to stabilize training and enable large upscaling factors [S1, unofficial].

**Formulas**
The training objective combines standard adversarial losses with physics-informed constraints that enforce satisfaction of governing physical equations [S1, unofficial]. The exact mathematical formulation of the physics loss is not provided in the sources [S1, unofficial].

**Parameters**
*   **Upscaling Factor:** 8× per dimension (e.g., $64^3 \rightarrow 512^3$) [S1, unofficial].
*   **Training Time:** Approximately 60 seconds for the reported $512^3$ generation [S1, unofficial].
*   **$\lambda_{phys}$:** Not given in the sources.

**Edge Cases and Pitfalls**
*   **Evaluation Limitations:** The method was evaluated only on synthetic buoyant smoke data [S1, unofficial].
*   **Metrics:** No quantitative reconstruction metrics (e.g., PSNR, SSIM) were reported in the source [S1, unofficial].
*   **Generalization:** Performance on non-synthetic or different physical regimes is not documented [S1, unofficial].

## Subtopics

### SSRTVD
The first GAN-based spatial super-resolution method for time-varying volumetric data, designed to resolve frame-to-frame inconsistency that arises when spatial SR is applied independently to each timestep [S1, unofficial]. It distinguishes itself from single-volume GANs by employing a temporal discriminator on triplets of consecutive volumes to enforce temporal coherence, and differs from temporal interpolation methods like TSR-TVD by focusing on spatial upscaling with advection-aligned constraints [S1, unofficial].

### STNet
An end-to-end GAN framework that extends super-resolution to joint spatial and temporal dimensions by performing feature-space temporal interpolation followed by voxel-shuffle spatial upscaling [S1, unofficial]. It distinguishes itself from single-volume GANs by using a ConvLSTM-based discriminator for spatiotemporal realism and includes a cycle-loss pre-training stage that utilizes unlabeled low-resolution data [S1, unofficial]. Unlike methods focusing solely on spatial resolution, STNet optimizes PSNR-oriented losses to maintain fidelity across time [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Fast inference; generates $512^3$ volumes from $64^3$ inputs within 60 seconds [S1, unofficial].
*   **Memory Complexity:** Reduced compared to full 3D convolutional methods due to the orthogonal 2D slice decomposition [S1, unofficial].
*   **Performance:** Produces detailed turbulent structures competitive with direct numerical simulation (DNS) [S1, unofficial].
*   **Strengths:** Enables efficient high-resolution ($512^3$) super-resolution; incorporates physical laws for consistency; avoids memory bottlenecks of 3D convolutions [S1, unofficial].
*   **Limitations:** Evaluated only on synthetic buoyant smoke; lacks quantitative metric reporting; generalization to other flow types is not established [S1, unofficial].
*   **When to Use:** When high-resolution volumetric data is needed quickly from low-resolution simulations and physical consistency is prioritized over purely statistical fidelity, particularly for fluid dynamics like smoke [S1, unofficial].
*   **When Not to Use:** When quantitative reconstruction accuracy metrics are required for validation, or when dealing with data types not covered by the physics constraints used in training [S1, unofficial].

## Background
Originating from work by Werhahn et al. [158], this method is part of a broader trend in scientific visualization to apply deep learning to volume data [S1, unofficial]. It builds on the concept of physics-informed neural networks (PINNs) by integrating governing equation constraints directly into the GAN training objective, seeking physically consistent reconstructions rather than minimizing purely statistical reconstruction error [S1, unofficial]. The approach addresses the computational cost of direct numerical simulation (DNS) by providing a fast alternative for generating high-fidelity turbulent structures [S1, unofficial].

## Sources
[S1] Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
