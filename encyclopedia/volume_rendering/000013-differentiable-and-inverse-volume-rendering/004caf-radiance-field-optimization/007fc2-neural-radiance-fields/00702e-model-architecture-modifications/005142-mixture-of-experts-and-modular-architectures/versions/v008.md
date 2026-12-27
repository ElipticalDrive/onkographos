# Mixture-of-Experts and Modular Architectures
## Overview
Mixture-of-Experts and Modular Architectures modify the baseline NeRF architecture by replacing the monolithic MLP with specialized branches or modular experts [S1, S2]. This family partitions the input space or processing pipeline to handle complex data distributions, large-scale scenes, or time-varying volumetric data, distinguishing itself from simple parallelization (like [MIMO-NeRF-self-R2](11400-mimo-nerf-self-r2.md)) or explicit grid decompositions (like [Voxel and Sparse Grid Representations](13738-voxel-and-sparse-grid-representations.md)) by using learned routing or reformulated multi-input multi-output networks [S1, S2].
## Shared principles

## Subtopics

### [MIMO-NeRF-self-R2](11400-mimo-nerf-self-r2.md)
A configuration of the MIMO-NeRF architecture that employs two reformulated MIMO MLPs with reduction factors $R^1=1$ and $R^2=1$. It addresses the high computational cost of NeRF training by reducing the number of parallel MLP evaluations per batch compared to the base method. It sets itself apart from sibling variants by fixing both reduction factors to unity, yielding a total MLP count of $N \frac{2}{N_p}$.

### [Mixture-of-Experts Implicit Neural Representation](13765-mixture-of-experts-implicit-neural-representation.md)
Mixture-of-Experts Implicit Neural Representation (MoE-INR) is an architecture for time-varying volumetric data compression that automates the subdivision of spatiotemporal fields and dynamically assigns input coordinates to specialized expert networks. It solves the limitations of conventional INRs (which struggle with complex features using a single network) and grid-based INRs (which suffer from boundary discontinuity artifacts due to manual decomposition) by using a shared encoder to maintain cross-boundary continuity while allowing experts to specialize in distinct subdomains. Unlike siblings like [MIMO-NeRF-self-R2](11400-mimo-nerf-self-r2.md) which may use different routing or ensemble strategies, MoE-INR specifically targets scientific visualization datasets with a unified framework that can emulate conventional, grid-based, or ensemble INRs by adjusting the number of experts and pre-training schemes.

### MIMO-NeRF-self-R3
**Definition:** A variant employing $N_p-1$ reformulated MIMO MLPs with reduction factors $R^1=1, \dots, R^{N_p-1}=1$ [S1].
**Formula:** The total number of MLPs running is calculated as $\sum_{m=1}^{N_p-1} \frac{N}{N_p} R^m = N \frac{N_p-1}{N_p} < N$ [S1].
**Performance:** On the Blender dataset with $N_p=4$, MIMO-NeRF-self-R3 achieves PSNR 30.89, SSIM 0.949, LPIPS 0.060, and T-time 5.05h [S1]. On the LLFF dataset with $N_p=4$, it achieves PSNR 27.27, SSIM 0.860, LPIPS 0.171, and T-time 3.78h [S1]. On the Blender dataset with $N_p=8$, it achieves PSNR 29.88, SSIM 0.937, LPIPS 0.080, and T-time 7.75h [S1]. On the LLFF dataset with $N_p=8$, it achieves PSNR 25.66, SSIM 0.797, LPIPS 0.243, and T-time 5.97h [S1].

### Uniform Dispatch with Capacity Factor
**Definition:** A dispatching strategy for MLP-based gating that limits the number of input samples per NeRF expert to ensure uniform tensor dimensions, balanced computation, and predictable communication overheads, dropping overflow points and zero-padding unused capacity [S2].
**Mechanism:** Dispatch points to experts based on gating indexes [S2]. If an expert's capacity is exceeded, drop overflow points [S2]. If capacity is not fully used, zero-pad the tensor to maintain uniform shape [S2].
**Formula:** Maximum samples per expert $kBC_e = \lceil \frac{B}{n} C_f \rceil$, where $B$ is total batch size, $n$ is number of NeRF experts, and $k$ is number of chosen experts per sample [S2].
**Parameters:** Capacity factor $C_f$: limits input sample number per expert [S2]. Empirically set to 1.0 in training to avoid consuming extra memory [S2].
**Pitfalls:** Using uniform dispatch during inference causes accuracy degradation and rendering artifacts due to dropped sample points, because the single gate network is less robust to point dropping than stacked MoE layers [S2].

## Background
MIMO-NeRF was introduced in 2023 to accelerate training via multi-input multi-output MLPs [S1]. MoE-INR targets time-varying volumetric data compression using policy networks and shared encoders [S1]. Switch-NeRF handles large-scale scenes with capacity-constrained dispatching [S2].
## Sources
[S1] MIMO-NeRF: Fast Neural Rendering with Multi-input Multi-output Neural Radiance Fields, https://arxiv.org/abs/2310.01821v1, fetched 2026-10-26
[S2] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
