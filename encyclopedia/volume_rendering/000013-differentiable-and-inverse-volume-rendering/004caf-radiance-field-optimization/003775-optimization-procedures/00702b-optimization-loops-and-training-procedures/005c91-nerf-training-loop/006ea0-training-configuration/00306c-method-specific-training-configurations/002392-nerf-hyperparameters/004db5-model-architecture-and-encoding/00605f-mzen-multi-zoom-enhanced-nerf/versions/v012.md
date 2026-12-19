# MZEN (Multi-zoom Enhanced NeRF)

Also called: Multi-zoom Enhanced NeRF

## Overview
MZEN is a 3-D reconstruction framework designed for industrial imaging systems (e.g., optical microscopes, digital inspection cameras, SEMs) where camera poses are unknown and images are captured at significantly different optical magnifications [S1]. It solves the problem of geometric inconsistency across zoom levels by explicitly modeling optical zoom as a learnable intrinsic parameter and using cross-zoom pose registration to align non-overlapping views [S1]. Unlike alternatives such as Mip-NeRF, Zip-NeRF, or CamP, which require high-resolution image pyramids or external pose initialization, MZEN operates at native resolution and does not require initial pose estimates [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   A set of $N$ images $\mathcal{I} = \{I_k\}_{k=1}^N$ captured at varying zoom levels [S1].
*   Rough initial estimates for the zoom parameter $\xi_k$ for each image, derived from camera dial readings or object apparent size [S1].
*   Base focal length $f = (f_x, f_y)$ and principal point $c = (c_x, c_y)$ [S1].

**Outputs:**
*   Optimized NeRF parameters $\Theta$ defining the radiance field [S1].
*   Optimized camera poses $\Pi = \{\Pi_k\}_{k=1}^N$, where $\Pi_k = (R_k, t_k, f, c, \xi_k)$ [S1].

### Data Structures
The method relies on the standard NeRF architecture defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).
*   **NeRF Parameters ($\Theta$):** Weights of the radiance field network [S1].
*   **Camera Pose ($\Pi_k$):** A tuple containing rotation $R_k \in SO(3)$, translation $t_k \in \mathbb{R}^3$, base focal length $f$, principal point $c$, and the learnable zoom parameter $\xi_k \ge 1$ [S1].
*   **Image Set Partition:** The input images are split into two sets: $N_{out}$ most zoomed-out images (indices $i = 1, \dots, N_{out}$), where $\xi_i \approx 1$ [S1]. $N_{in}$ zoomed-in images (indices $j = N_{out}+1, \dots, N$), where $\xi_j > 1$ [S1].
*   **Memory Layout:** Not given in the sources.

### Steps
The training procedure consists of three distinct phases to ensure stable convergence [S1].

**Phase A: Global Pose Bootstrap**
1. Initialize zoom parameters for the $N_{out}$ zoomed-out images: $\xi_i = 1$ [S1].
2. Randomly initialize NeRF parameters $\Theta^{(A)}$, rotations $R_i$, translations $t_i$, and focal lengths $f^{(A)}$ for the $N_{out}$ images [S1].
3. Withhold all zoomed-in images ($j > N_{out}$) from the training set [S1].
4. Minimize the coarse loss $L_{coarse}$ over the $N_{out}$ images to obtain coarse NeRF parameters $\Theta^{(A)}$ and globally consistent poses $\Pi^{(A)}$ [S1].
   $$ L_{coarse} = \sum_{i=1}^{N_{out}} \| F_{\Theta^{(A)}}(\Theta^{(A)}, \Pi^{(A)}) - I_i \|_2^2 $$
   where $F_{\Theta}$ is the differentiable volume renderer [S1].

**Phase B: Cross-Zoom Pose Registration**
This phase initializes poses for zoomed-in images by leveraging the coarse model from Phase A [S1].
1. Freeze NeRF parameters at $\Theta^{(A)}$ [S1].
2. For each zoomed-in image $I_j$ ($j > N_{out}$):
   a. Find the best matching zoomed-out image $g^*(j)$ from the set of $N_{out}$ images [S1].
   b. Extract the central $1/\xi_j$ crop from the zoomed-out image $I_{g^*(j)}$ [S1].
   c. Bilinearly resize the crop to the native resolution of $I_j$ to create a surrogate view $\tilde{I}_{g^*(j) \to j}$ [S1].
   d. Select $g^*(j)$ that minimizes the RGB mean-squared error between $I_j$ and $\tilde{I}_{g^*(j) \to j}$ [S1].
3. Initialize the pose $\Pi_j$ for image $j$ by copying the rotation $R$, translation $t$, and focal length $f$ from the matched zoomed-out image $g^*(j)$ [S1]. This is "pose priming" [S1].
4. Optimize only the rotation $R_j$, translation $t_j$, and zoom parameter $\xi_j$ for each zoomed-in image $j$ by minimizing the pose loss $L_{pose}$ [S1]. Intrinsics $f, c$ remain fixed from the surrogate [S1].
   $$ L_{pose} = \sum_{j=N_{out}+1}^{N} \| F_{\Theta^{(A)}}(\Theta^{(A)}, \Pi^{(B)}) - I_j \|_2^2 $$
   where $\Pi^{(B)}$ denotes the provisional full pose set [S1].
5. Output the provisional pose set $\Pi^{(B)} = \{\Pi_i^{(A)}\}_{i=1}^{N_{out}} \cup \{\Pi_j^{(B)}\}_{j=N_{out}+1}^{N}$ [S1].

**Phase C: Joint Refinement**
1. Initialize NeRF parameters $\Theta^{(C)} = \Theta^{(A)}$ [S1].
2. Unfreeze all NeRF parameters and all camera pose parameters (including all $\xi_k$) [S1].
3. Optimize $\Theta^{(C)}$ and $\Pi^{(B)}$ jointly for all $N$ images by minimizing the fine loss $L_{fine}$ [S1].
   $$ L_{fine} = \sum_{k=1}^{N} \| F_{\Theta^{(C)}}(\Theta^{(C)}, \Pi^{(B)}) - I_k \|_2^2 $$
4. The result is a pixel-accurate radiance field and camera poses [S1].

### Camera Model and Formulas
The effective intrinsic matrix $K_{eff}^k$ for image $k$ is defined as [S1]:
$$ K_{eff}^k = \text{diag}(\xi_k f_x, \xi_k f_y, 1) $$
Here, $f = (f_x, f_y)$ is the shared base focal length, and $\xi_k$ is the learnable zoom parameter [S1]. This differs from CamP, which treats focal length as a perturbed parameter for every view [S1].

### Parameters
*   **Zoom Parameter ($\xi_k$):** Learnable intrinsic parameter. $\xi_k = 1$ for zoomed-out frames, $\xi_k > 1$ for zoomed-in frames [S1].
*   **Step Size ($\eta$):** Must satisfy $\eta \in (0, 1/L]$ where $L$ is the Lipschitz constant of the gradients [S1].
*   **PL Constant ($\mu$):** Positive constant defining the local Polyak-Łojasiewicz condition [S1].
*   **Lipschitz Constant ($L$):** Positive constant such that $\|\nabla L_j(a) - \nabla L_j(b)\|_2 \leq L\|a - b\|_2$ [S1].
*   **Convergence Rate:** Under the PL condition $\|\nabla L_j(\Pi)\|_2^2 \geq 2\mu (L_j(\Pi) - L^*_j)$, the excess loss contracts linearly as $e^{(t+1)} \leq (1 - \eta\mu) e^{(t)}$ [S1].

### Edge Cases and Pitfalls
*   **Instability:** Simultaneous optimization of NeRF parameters and camera poses across all zoom levels is unstable. The three-phase schedule is required [S1].
*   **Unidentifiability:** Standard NeRF formulations assume fixed or small zoom perturbations. Significant magnification changes couple translation, scale, and focal length in an unidentifiable way, causing pose-free NeRFs to fail [S1].
*   **Convergence:** Pose priming (Phase B) converges faster than random initialization because the initial error is $O(\delta^2)$ (crop misregistration) compared to $O(\sigma_{rand}^2)$ (random noise), where $\delta \ll \sigma_{rand}$ [S1].

## Operating characteristics
*   **Stability:** The three-phase schedule ensures stable convergence where simultaneous optimization fails [S1].
*   **Performance:** MZEN outperforms ablations that skip Phase B (no cross-zoom surrogate matching) or train only on zoomed-in images [S1]. Wide-field views provide necessary global constraints [S1].
*   **Resolution:** Operates at native resolution for all frames, avoiding the need for high-resolution image pyramids [S1].
*   **Initialization:** Does not require external pose initialization (e.g., from SfM) [S1].

## Background
MZEN was introduced to address limitations in industrial imaging systems (optical microscopes, digital inspection cameras, SEMs) where exact camera calibration is unavailable and specimen stage movement is minimal (microns), causing classical Structure-from-Motion (SfM) to fail [S1]. It explicitly models optical zoom as a learnable intrinsic parameter to handle varying magnifications without requiring consistent fields of view or reliable pose initialization [S1].

## Sources
[S1] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
