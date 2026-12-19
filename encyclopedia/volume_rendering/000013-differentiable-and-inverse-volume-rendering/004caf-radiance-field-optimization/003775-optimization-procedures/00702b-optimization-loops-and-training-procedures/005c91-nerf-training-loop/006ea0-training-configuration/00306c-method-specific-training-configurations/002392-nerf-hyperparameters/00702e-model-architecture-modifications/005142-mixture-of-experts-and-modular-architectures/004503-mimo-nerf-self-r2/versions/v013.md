# MIMO-NeRF-self-R2
## Overview
MIMO-NeRF-self-R2 is a configuration of the MIMO-NeRF architecture that utilizes two reformulated Multi-Input Multi-Output (MIMO) Multi-Layer Perceptrons (MLPs) with reduction factors $R^1=1$ and $R^2=1$ [S1]. It reduces the computational cost of Neural Radiance Field (NeRF) training by grouping rays and processing them through shared MLPs, thereby decreasing the total number of MLP forward passes per training step [S1]. It sets itself apart from its parent, Mixture-of-Experts and Modular Architectures, by fixing both reduction factors to unity, which yields a predictable $2/N_p$ reduction in active MLP count [S1].

## How it works
MIMO-NeRF-self-R2 operates within the MIMO-NeRF framework, which groups rays to share MLP computations [S1]. The method is defined by its specific choice of reduction factors for its two reformulated MIMO MLPs [S1].

**Inputs and Outputs:**
*   **Inputs:** The total number of expert MLPs $N$, the number of parallel processing units (group size) $N_p$, and the reduction factors $R^1=1, R^2=1$ [S1].
*   **Outputs:** Rendered images and gradients for network optimization [G].

**Data Structures:**
The method relies on the grouping of rays [S1]. Rays are distributed into batches of size $N_p$ for parallel processing across the reformulated MLPs [S1].

**Parameters:**
*   $N$: Total number of MLPs in the base MIMO-NeRF configuration [S1].
*   $N_p$: Number of parallel processing units (group size). Typical values cited are $N_p=4$ and $N_p=8$ [S1].
*   $R^1$: Reduction factor for the first MLP stage. Fixed at $1$ [S1].
*   $R^2$: Reduction factor for the second MLP stage. Fixed at $1$ [S1].

**Formulas:**
The total number of MLPs running in MIMO-NeRF-self-R2 is calculated as [S1]:
$$ \sum_{m=1}^2 \frac{N}{N_p} R^m = N \frac{2}{N_p} < N \text{ when } N_p > 2 $$
This formula indicates that the computational load is reduced by a factor of $2/N_p$ relative to the baseline $N$ MLPs, provided $N_p > 2$ [S1].

**Steps:**
1.  Initialize the MIMO-NeRF architecture with $N$ MLPs and set the parallel processing group size to $N_p$ [S1].
2.  Configure the reformulation strategy to use exactly two MIMO MLPs [S1].
3.  Set the reduction factors for both MLPs to unity: $R^1 = 1$ and $R^2 = 1$ [S1].
4.  During training, group rays into batches of size $N_p$ [S1].
5.  Process the grouped rays through the two reformulated MIMO MLPs, executing $N \frac{2}{N_p}$ distinct forward passes per batch [S1].
6.  Update the network weights using standard differentiable rendering optimization [G].

**Edge Cases and Pitfalls:**
*   The inequality $N \frac{2}{N_p} < N$ holds only when $N_p > 2$ [S1].
*   When a group shift is conducted, padding is performed, which adds to the number of group shifts [S1]. The number of group shifts is equal to or smaller than the number of reformulated MIMO MLPs, making the effect small [S1].

## Subtopics

### MIMO-NeRF-self-R5
A variant using two reformulated MIMO MLPs with reduction factors $R^1=1$ and $R^2=N_p/2$ [S1]. The total number of MLPs running is calculated as $\sum_{m=1}^2 \frac{N}{N_p} R^m = N \left( \frac{1}{2} + \frac{1}{N_p} \right) < N$ when $N_p > 2$ [S1]. On the Blender dataset with $N_p=4$, it achieves PSNR 29.81, SSIM 0.939, LPIPS 0.076, and T-time 4.38h [S1]. On the LLFF dataset with $N_p=4$, it achieves PSNR 26.61, SSIM 0.838, LPIPS 0.202, and T-time 3.37h [S1]. This method is identical to MIMO-NeRF-self-R1 when $N_p=4$ [S1].

### MIMO-NeRF-self-R4
A variant adopting two reformulated MIMO MLPs with reduction factors $R^1=1$ and $R^2=2$ [S1]. The total number of MLPs running is calculated as $\sum_{m=1}^2 \frac{N}{N_p} R^m = N \frac{3}{N_p} < N$ when $N_p > 3$ [S1]. On the Blender dataset with $N_p=4$, it achieves PSNR 29.86, SSIM 0.939, LPIPS 0.077, and T-time 3.33h [S1]. On the LLFF dataset with $N_p=4$, it achieves PSNR 26.61, SSIM 0.836, LPIPS 0.205, and T-time 2.41h [S1]. This method is identical to MIMO-NeRF-self-R1 when $N_p=4$ [S1].

### MIMO-NeRF-self-R6
A variant using three reformulated MIMO MLPs with reduction factors $R^1=1, R^2=1, R^3=1$ [S1]. The total number of MLPs running is calculated as $\sum_{m=1}^3 \frac{N}{N_p} R^m = N \frac{3}{N_p} < N$ when $N_p > 3$ [S1]. On the Blender dataset with $N_p=4$, it achieves PSNR 30.11, SSIM 0.941, LPIPS 0.074, and T-time 3.76h [S1]. On the LLFF dataset with $N_p=4$, it achieves PSNR 26.41, SSIM 0.830, LPIPS 0.208, and T-time 2.73h [S1]. This method is identical to MIMO-NeRF-self-R3 when $N_p=4$ [S1].

## Operating characteristics
**Time and Memory Complexity:**
The method reduces the number of active MLP forward passes by a factor of $2/N_p$ compared to the baseline $N$ MLPs, assuming $N_p > 2$ [S1]. This reduction directly translates to faster training times (T-time) compared to the original NeRF [S1].

**Measured Performance:**
*   **Blender Dataset ($N_p=4$):** PSNR 30.95, SSIM 0.950, LPIPS 0.060, T-time 3.65h [S1].
*   **LLFF Dataset ($N_p=4$):** PSNR 27.35, SSIM 0.861, LPIPS 0.169, T-time 2.70h [S1].
*   **Blender Dataset ($N_p=8$):** PSNR 30.02, SSIM 0.940, LPIPS 0.076, T-time 2.61h [S1].
*   **LLFF Dataset ($N_p=8$):** PSNR 26.52, SSIM 0.833, LPIPS 0.207, T-time 2.13h [S1].

**Scaling:**
Increasing $N_p$ from 4 to 8 reduces training time significantly (e.g., from 3.65h to 2.61h on Blender) while causing a moderate drop in PSNR (30.95 to 30.02) and SSIM (0.950 to 0.940) [S1].

**Strengths and Limitations:**
MIMO-NeRF-self-R2 achieves performance comparable to MIMO-NeRF-distill while achieving faster training than the original NeRF [S1]. However, it is generally outperformed by MIMO-NeRF-self-R1 (the main experiment variant) in terms of PSNR, SSIM, and LPIPS on most datasets and $N_p$ values [S1].

## Background
MIMO-NeRF-self-R2 was introduced in the paper "MIMO-NeRF: Fast Neural Rendering with Multi-input Multi-output Neural Radiance Fields" [S1]. The paper focuses on grouping methods that can be conducted per ray, noting that in typical NeRF training, rendering is performed for randomly sampled rays, and a batch does not necessarily include near rays [S1]. The method is part of a family of reformulation methods designed to optimize the efficiency of MIMO-NeRF by adjusting the number of MLPs running and their reduction factors [S1].

## Sources
[S1] MIMO-NeRF: Fast Neural Rendering with Multi-input Multi-output Neural Radiance Fields, https://arxiv.org/abs/2310.01821v1, fetched 2026-10-26
