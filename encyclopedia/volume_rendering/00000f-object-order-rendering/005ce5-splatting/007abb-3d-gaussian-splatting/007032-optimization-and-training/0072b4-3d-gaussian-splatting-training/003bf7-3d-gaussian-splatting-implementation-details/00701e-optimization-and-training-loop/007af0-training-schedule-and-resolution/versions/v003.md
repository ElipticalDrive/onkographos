# Training Schedule and Resolution


## Overview
This family addresses the computational overhead and slow convergence associated with training 3D Gaussian Splatting (3DGS) models directly at full resolution [S1]. It improves training efficiency by gradually increasing rendering resolution or condensing the iteration schedule, allowing the model to capture coarse structures early and refine fine details later [S1]. Unlike hierarchical feature learning or progressive NeRF approaches that modify network bandwidth or frequency encoding, this family focuses solely on adjusting output resolution or iteration counts while preserving the model’s internal representation [S1].

## Shared principles
The shared mechanism across this family is the dynamic adjustment of training complexity over time to accelerate convergence without sacrificing reconstruction quality [S1]. This is achieved through two primary mechanisms:
1. **Progressive Resolution:** Starting with low-resolution rendering to enable faster iteration and broader spatial updates, then gradually increasing resolution toward the target [S1]. This reduces the number of pixels processed per iteration in early stages [S1].
2. **Condensed Schedules:** Leveraging sufficiently dense initial point clouds to drastically reduce the total number of required training iterations by skipping early densification steps and introducing intermediate pseudo-view depth optimization [Gaussian Primitive Training Schedule](18977-gaussian-primitive-training-schedule.md).

## Subtopics

### [Frequency Guided Resolution Scheduler](15751-frequency-guided-resolution-scheduler.md)
A strategy that schedules rendering resolution throughout optimization by distributing steps based on frequency energy. It sets apart from naive multi-resolution training by using Fourier domain analysis to determine the precise iteration count for each resolution level, ensuring that low-frequency components are stabilized before high-frequency details are introduced, thereby avoiding aliasing artifacts associated with simple spatial downsampling [15751-frequency-guided-resolution-scheduler.md].

### [Gaussian Primitive Training Schedule](18977-gaussian-primitive-training-schedule.md)
A condensed optimization procedure that leverages sufficiently dense initial point clouds to drastically reduce the required training iterations. It is distinguished from standard 3D Gaussian Splatting by skipping densification for the first 1,500 iterations and adjusting the densification frequency to occur once every 500 iterations thereafter, replacing the standard 300,000-iteration process with a structured 6,000-iteration schedule involving intermediate pseudo-view depth optimization [18977-gaussian-primitive-training-schedule.md].

### Progressive Resolution Scheduling
- **Definition**: A training strategy that gradually increases rendering resolution during training to improve convergence speed and reduce computational overhead, starting from low resolution and increasing toward the target [S1].
- **Formula**: The rendering resolution at iteration $t$ is defined as:
  $$ R_t = R_{max} \cdot \left(\frac{t}{T}\right)^\gamma $$
  where $R_t$ is the resolution at training step $t$, $R_{max}$ is the final resolution, $T$ is the total training steps, and $\gamma$ controls the growth rate [S1].
- **Parameters**: Initial resolution: 540x960. Final resolution: 1080x1920 [S1].

## Background
Standard 3D Gaussian Splatting models trained directly at full resolution (e.g., 1080×1920) often lead to slow convergence and high computational overhead [S1]. To address this, multi-scale rendering strategies were proposed to gradually increase the rendering resolution during training [S1]. Unlike hierarchical feature learning methods or progressive NeRF approaches that increase network bandwidth or frequency encoding, this approach focuses solely on progressive resolution scheduling, preserving the model’s internal representation while adjusting output resolution [S1]. Condensed schedules were subsequently developed to leverage dense initial point clouds, reducing the need for extensive densification steps typical in standard 3DGS [Gaussian Primitive Training Schedule](18977-gaussian-primitive-training-schedule.md).

## Sources
[S1] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
