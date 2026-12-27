# Space-Time Image Formation Model
Also called: 4D density function model
## Overview
The Space-Time Image Formation Model represents a continuously deforming 3D object as a 4D density function $h(x, y, z, t)$, discretized into a sequence of $N_k$ frames, each treated as an approximately static 3D volume [S1, unofficial]. It formulates tomographic reconstruction for dynamic scenes as a block-diagonal linear system, solving for each frame's volume independently within the forward projection operator [S1, unofficial]. It builds on [Physics-Based Image Formation Models](8344-physics-based-image-formation-models.md) and differs from [B-mode Image Reconstruction](5511-b-mode-image-reconstruction.md) and [NeFTY](18902-nefty-neural-field-thermal-tomography.md) by explicitly discretizing temporal deformation into independent static frames rather than modeling wave propagation or thermal diffusion [S1, unofficial].

## How it works
**Inputs:**
- $N_p$: Total number of captured projection images [S1, unofficial].
- $N_k$: Number of reconstructed frames (time steps), where $N_k \le N_p$ [S1, unofficial].
- $N_\theta$: Number of projections contributing to each frame, typically $N_\theta = N_p / N_k$ [S1, unofficial].
- $M$: Number of pixels in a single projection image [S1, unofficial].
- $N_v$: Number of voxels in the 3D grid for each frame [S1, unofficial].

**Outputs:**
- $\mathbf{f}$: The reconstructed 4D density volume, represented as a vector in $\mathbb{R}^{N_v N_k}$ [S1, unofficial].

**Data Structures:**
The 4D density volume is described by a column vector $\mathbf{f}$ composed of $N_k$ sub-vectors $\mathbf{f}_t$, where each $\mathbf{f}_t \in \mathbb{R}^{N_v}$ represents the 3D volume at the $t$-th time step [S1, unofficial]:
$$
\mathbf{f} = \{\mathbf{f}_0, \mathbf{f}_1, \dots, \mathbf{f}_{N_k-1}\}
$$
The measured data is a vector $\mathbf{p}$ containing the sinogram data for all frames [S1, unofficial]:
$$
\mathbf{p} = \{\mathbf{p}_0, \mathbf{p}_1, \dots, \mathbf{p}_{N_k-1}\}
$$
where $\mathbf{p}_t \in \mathbb{R}^{N_\theta M}$ is the vector of measured data for frame $t$ [S1, unofficial].

**Formulas:**
The tomography problem is expressed as a linear system $\mathbf{A} \mathbf{f} = \mathbf{p}$ [S1, unofficial]. The matrix $\mathbf{A}$ is a block diagonal matrix where each block $\mathbf{A}_t \in \mathbb{R}^{N_\theta M \times N_v}$ models the Radon transform operator for the $N_\theta$ projections contributing to the $t$-th frame [S1, unofficial]:
$$
\mathbf{A} = \begin{pmatrix} 
\mathbf{A}_0 & & & \\ 
& \ddots & & \\ 
& & \mathbf{A}_t & \\ 
& & & \ddots \\ 
& & & & \mathbf{A}_{N_k-1} 
\end{pmatrix}
$$
The forward projection for each frame computes $\hat{\mathbf{p}}_t = \mathbf{A}_t \mathbf{f}_t$ [S1, unofficial].

**Steps:**
1. Discretize the temporal domain into $N_k$ frames [S1, unofficial].
2. Assign $N_\theta$ unique projection angles to each frame, distributing the total $N_p$ projections such that $N_\theta = N_p / N_k$ [S1, unofficial].
3. Construct the block-diagonal Radon transform matrix $\mathbf{A}$ where each block $\mathbf{A}_t$ maps the voxel grid $\mathbf{f}_t$ to the sinogram $\mathbf{p}_t$ [S1, unofficial].
4. Solve the linear system $\mathbf{A}\mathbf{f} = \mathbf{p}$ to recover $\mathbf{f}$ [S1, unofficial]. The sources do not specify the exact solver or regularization routine used to handle the ill-posed nature of the inverse problem [G].

**Parameters:**
- $N_k$: Number of reconstructed frames. Constraint: $N_k \le N_p$ [S1, unofficial].
- $N_\theta$: Number of projections per frame. Typical value: $N_\theta = N_p / N_k$ [S1, unofficial].
- $N_{min}$: Minimum number of projections for acceptable quality. Values such as $N_{min} = 10$ are noted for achieving results [S1, unofficial].

**Edge Cases and Pitfalls:**
- The problem is ill-posed when few projections are used per frame [S1, unofficial].
- The sampling strategy is decoupled from deformation magnitude, allowing $N_k$ to be chosen post-capture [S1, unofficial].
- Rapid deformation within a frame's time window violates the static assumption and degrades reconstruction quality [G].

## Subtopics

### [Space-time representations](6885-space-time-representations.md)
Models dynamic scenes by extending the query space to include time as a direct input, omitting explicit deformation networks. Unlike warp-based methods that separate geometry into a canonical form and a dynamic transformation, it uses a single unified function to regress dynamic properties, tolerating topology changes but suffering from time inconsistency.

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: $O(N_v N_k)$ to store the 4D volume vector $\mathbf{f}$ [S1, unofficial].
- Strengths: Sampling strategy is decoupled from deformation magnitude; $N_k$ can be chosen post-capture; each unique projection angle provides extra information for high-quality reconstruction [S1, unofficial].
- Limitations: Ill-posed with few projections per frame; assumes approximate static geometry per frame [S1, unofficial].
- When to use: When topology changes are expected, or when post-capture choice of temporal resolution is desired [S1, unofficial].
- When not to use: When high temporal consistency is required without additional regularization, or when deformation is too rapid for the static frame assumption [G].

## Background
The Space-Time Image Formation Model was introduced in the context of space-time tomographic reconstruction of deforming objects [S1, unofficial]. It addresses the challenge of reconstructing 3D objects that undergo continuous deformation over time by discretizing the 4D density function into static frames [S1, unofficial]. The approach allows for the reconstruction of dynamic scenes using a sequence of projections, where each frame is reconstructed from a subset of the total projections [S1, unofficial].

## Sources
[S1] Space-Time Tomographic Reconstruction of Deforming Objects, https://vccimaging.org/Publications/Zang2020Thesis/Zang2020Thesis.pdf, fetched 2026-10-30 (unofficial)
