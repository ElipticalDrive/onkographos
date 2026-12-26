# Dynamic Sampling Distance Adjustment

## Overview
Dynamic Sampling Distance Adjustment encompasses techniques that modify the distance between sample points along a ray during rendering to balance visual fidelity and computational performance [G]. It solves the problem of fixed sampling rates being either too coarse (causing aliasing) or too fine (causing performance bottlenecks) for varying scene complexities or hardware capabilities [G]. It sets itself apart from static adaptive methods by dynamically computing the step size $\Delta t$ per frame or per ray, rather than relying on pre-computed static grids or fixed heuristics [G].

## Shared principles
The family shares the core mechanism of varying the ray marching step size $\Delta t$ based on runtime metrics [G]. The general ray marching loop iterates along a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $t$ is advanced by $\Delta t$ [G]. The value of $\Delta t$ is not constant; it is determined by a controller or heuristic [G]. Common inputs to the adjustment logic include frame time budgets, hardware performance scores, view direction, or local geometric density [G]. The output is a modified $\Delta t$ used in the traversal loop [G]. The fundamental trade-off is between sampling density (quality) and traversal cost (speed) [G].

## Subtopics

### [VTK Frame Rate Targeting & Adaptive Sampling](12375-vtk-frame-rate-targeting-adaptive-sampling.md)
Adjusts sampling distance globally to meet a target frame rate by distributing time budgets among scene props. Choose when using VTK and strict frame rate guarantees are required.

### [View Adapted Stepping Distances](13215-view-adapted-stepping-distances.md)
Aligns sample points with voxel faces to enable bilinear interpolation, reducing computational cost by ~50%. Choose when interpolation cost is a bottleneck and view direction allows face alignment.

### [GPU-adaptive Volume Downsampling](19919-gpu-adaptive-volume-downsampling.md)
Decouples sampling rate from scene content, tying it to a one-time hardware benchmark. Choose for consistent performance across diverse hardware without manual tuning.

### [Dynamic Subsampling for Preview Rendering](22988-dynamic-subsampling-for-preview-rendering.md)
Combines image-space downsampling with ray-space subsampling based on supersegment density in an acceleration grid. Choose for interactive remote visualization of Volumetric Depth Images (VDI).

## Background
The concept of adaptive sampling in volume rendering originated with the need to handle the high computational cost of ray marching through dense datasets [G]. Early methods used static hierarchical structures (e.g., octrees) to skip empty space [G]. Dynamic adjustment emerged as a response to the limitations of static methods, which could not adapt to camera motion or varying display requirements [G]. VTK's implementation addresses real-time visualization needs, while view-adapted methods optimize the interpolation step [G]. Hardware-aware methods reflect the shift towards heterogeneous computing environments [G]. VDI-based preview methods address the specific challenges of remote visualization where bandwidth and latency dictate the need for approximate, high-frame-rate rendering [G].

## Sources
