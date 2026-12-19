# MZEN (Multi-zoom Enhanced NeRF)

Also called: Multi-zoom Enhanced NeRF

## Overview
MZEN is a framework for 3-D reconstruction from images with unknown camera poses where the optical zoom level varies significantly across views [S1]. It solves the problem of geometric inconsistency in pose-free NeRF when magnification changes, by explicitly modeling optical zoom as a learnable intrinsic parameter and using cross-zoom pose registration to align non-overlapping zoomed-in and zoomed-out views [S1]. Unlike Mip-NeRF, Zip-NeRF, and CamP, which rely on high-resolution image pyramids or external pose initialization, MZEN keeps every frame at native resolution and does not require external pose initialization [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ images $\mathcal{I} = \{I_k\}_{k=1}^N$. The set is partitioned into $N_{out}$ zoomed-out images (indices $i=1 \dots N_{out}$) and $N_{in}$ zoomed-in images (indices $j=N_{out}+1 \dots N$) [S1]. Each image has a rough initial estimate of its zoom parameter $\xi_k$ (e.g., from a dial reading or apparent size comparison) [S1].
*   **Outputs:** NeRF network parameters $\Theta$, camera poses $\Pi = \{R_k, t_k\}_{k=1}^N$, and zoom parameters $\{\xi_k\}_{k=1}^N$ [S1].

**Data Structures:**
*   **Camera Pose $\Pi_k$:** Defined as $(R_k, t_k, f, c, \xi_k)$, where $R_k \in SO(3)$ is rotation, $t_k \in \mathbb{R}^3$ is translation, $f=(f_x, f_y)$ is the shared base focal length, $c=(c_x, c_y)$ is the principal point, and $\xi_k \ge 1$ is the zoom parameter [S1].
*   **Effective Intrinsic Matrix:** $K_{eff}^k = \text{diag}(\xi_k f_x, \xi_k f_y, 1)$ [S1].
*   **NeRF Parameters $\Theta$:** The weights of the radiance field MLP [S1].

**Numbered Steps:**

1.  **Phase A: Global Pose Bootstrap**
    *   Initialize zoom parameters for the $N_{out}$ most zoomed-out images: $\xi_i = 1$ [S1].
    *   Randomly initialize NeRF parameters $\Theta^{(A)}$, rotations $R_i$, translations $t_i$, and focal lengths $f^{(A)}$ [S1].
    *   Withhold all zoomed-in images ($j > N_{out}$) from training [S1].
    *   Optimize $\Theta^{(A)}$, $R_i$, $t_i$, and $f^{(A)}$ by minimizing the coarse loss $L_{coarse}$ over the $N_{out}$ images [S1].
    *   Loss function:
        $$ L_{coarse} = \sum_{i=1}^{N_{out}} \| F_{\Theta^{(A)}}(\Theta^{(A)}, \Pi^{(A)}) - I_i \|_2^2 $$
        where $\Pi_i = (R_i, t_i, f, c, \xi_i)$ and $F_{\Theta}$ is the differentiable volume renderer [S1].
    *   Result: Coarse NeRF parameters $\Theta^{(A)}$ and globally consistent poses for zoomed-out views [S1].

2.  **Cross-Zoom Pose Registration (Initialization for Phase B)**
    *   For each zoomed-in image $I_j$ ($j > N_{out}$):
        *   Find the best matching zoomed-out image $g^*(j)$ from the set of $N_{out}$ images [S1].
        *   Extract the central $1/\xi_j$ crop from the zoomed-out image $I_{g^*(j)}$ [S1].
        *   Bilinearly resize the crop to the native resolution of $I_j$ to create a surrogate view $\tilde{I}_{g \to j}$ [S1].
        *   Select $g^*(j)$ that minimizes the RGB mean-squared error between $I_j$ and $\tilde{I}_{g \to j}$ [S1].
    *   **Pose Priming:** Initialize the pose for each zoomed-in view $j$ by copying the rotation $R$, translation $t$, and focal length $f$ from its nearest wide-field counterpart $g^*(j)$ [S1]. The zoom parameter $\xi_j$ is initialized from the rough estimate [S1].

3.  **Phase B: Zoom-in Pose Registration**
    *   Freeze NeRF parameters at $\Theta^{(A)}$ [S1].
    *   For each zoomed-in image $j$, optimize only the rotation $R_j$, translation $t_j$, and zoom parameter $\xi_j$ [S1].
    *   Intrinsics $f$ and $c$ copied from the surrogate remain fixed [S1].
    *   Minimize the pose loss $L_{pose}$:
        $$ L_{pose} = \sum_{j=N_{out}+1}^{N} \| F_{\Theta^{(A)}}(\Theta^{(A)}, \Pi^{(B)}) - I_j \|_2^2 $$
        where $\Pi_j = (R_j, t_j, f, c, \xi_j)$ [S1].
    *   Result: Provisional full pose set $\Pi^{(B)} = \{\Pi_i^{(A)}\}_{i=1}^{N_{out}} \cup \{\Pi_j^{(B)}\}_{j=N_{out}+1}^{N}$ [S1].

4.  **Phase C: Joint Refinement**
    *   Unfreeze NeRF parameters, initializing $\Theta^{(C)} = \Theta^{(A)}$ [S1].
    *   Optimize NeRF parameters $\Theta^{(C)}$ jointly with all camera pose parameters (including all zoom parameters $\{\xi_k\}$) for all $N$ images [S1].
    *   Minimize the fine loss $L_{fine}$:
        $$ L_{fine} = \sum_{k=1}^{N} \| F_{\Theta^{(C)}}(\Theta^{(C)}, \Pi^{(B)}) - I_k \|_2^2 $$
        [S1].
    *   Result: Pixel-accurate poses and refined radiance field [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def mzen_training(images, rough_zoom_estimates, N_out, num_iter_A, num_iter_B, num_iter_C, eta):
    """
    images: List of N numpy arrays [I_1, ..., I_N]
    rough_zoom_estimates: List of N initial zoom values [xi_1, ..., xi_N]
    N_out: Number of zoomed-out images
    num_iter_A, num_iter_B, num_iter_C: Iteration counts for each phase
    eta: Learning rate
    """
    N = len(images)
    
    # Phase A: Global Pose Bootstrap
    # Initialize parameters
    theta = init_nerf()
    R = [sample_so3() for _ in range(N_out)]
    t = [sample_translation() for _ in range(N_out)]
    f = sample_focal()
    c = np.array([0.0, 0.0])
    xi = [1.0] * N_out + rough_zoom_estimates[N_out:]
    
    # Optimize Phase A
    for _ in range(num_iter_A):
        loss = 0.0
        grads_theta = np.zeros_like(theta)
        grads_R = [np.zeros_like(R[i]) for i in range(N_out)]
        grads_t = [np.zeros_like(t[i]) for i in range(N_out)]
        grads_f = np.zeros_like(f)
        
        for i in range(N_out):
            pi_i = (R[i], t[i], f, c, xi[i])
            rendered_i = render_image(theta, pi_i)
            err = rendered_i - images[i]
            loss += np.mean(err**2)
            # Compute gradients via automatic differentiation
            g_theta, g_R, g_t, g_f = compute_gradients(loss, theta, R[i], t[i], f)
            grads_theta += g_theta
            grads_R[i] += g_R
            grads_t[i] += g_t
            grads_f += g_f
            
        # SGD updates
        theta -= eta * grads_theta
        for i in range(N_out):
            R[i] -= eta * grads_R[i]
            t[i] -= eta * grads_t[i]
        f -= eta * grads_f
        
    theta_A = theta.copy()
    poses_A = [(R[i].copy(), t[i].copy(), f.copy(), c.copy(), xi[i]) for i in range(N_out)]
    
    # Cross-Zoom Pose Registration
    poses_B = list(poses_A)
    
    for j in range(N_out, N):
        best_match_idx = -1
        min_mse = float('inf')
        
        # Find best matching zoomed-out image
        for i in range(N_out):
            # Extract central 1/xi[j] crop from ground-truth zoomed-out image I_g
            crop = central_crop(images[i], scale=1.0/rough_zoom_estimates[j])
            surrogate = bilinear_resize(crop, target_size=images[j].shape)
            
            mse = np.mean((surrogate - images[j])**2)
            if mse < min_mse:
                min_mse = mse
                best_match_idx = i
                
        # Pose Priming: Copy pose from best match
        R_j = poses_A[best_match_idx][0].copy()
        t_j = poses_A[best_match_idx][1].copy()
        f_j = poses_A[best_match_idx][2].copy()
        c_j = poses_A[best_match_idx][3].copy()
        xi_j = rough_zoom_estimates[j]
        
        poses_B.append((R_j, t_j, f_j, c_j, xi_j))
        
    # Phase B: Zoom-in Pose Registration
    # Freeze theta
    theta_B = theta_A
    
    for j in range(N_out, N):
        R_j, t_j, f_j, c_j, xi_j = poses_B[j]
        for _ in range(num_iter_B):
            pi_j = (R_j, t_j, f_j, c_j, xi_j)
            rendered_j = render_image(theta_B, pi_j)
            loss = np.mean((rendered_j - images[j])**2)
            
            # Backpropagate only w.r.t R_j, t_j, xi_j
            g_R, g_t, g_xi = compute_pose_gradients(loss, theta_B, R_j, t_j, xi_j)
            R_j -= eta * g_R
            t_j -= eta * g_t
            xi_j -= eta * g_xi
            
        poses_B[j] = (R_j, t_j, f_j, c_j, xi_j)
        
    # Phase C: Joint Refinement
    theta_C = theta_A.copy()
    poses_C = [list(p) for p in poses_B]
    
    for _ in range(num_iter_C):
        loss = 0.0
        for k in range(N):
            pi_k = tuple(poses_C[k])
            rendered_k = render_image(theta_C, pi_k)
            loss += np.mean((rendered_k - images[k])**2)
            
        # Backpropagate w.r.t theta_C and all pose parameters
        g_theta, g_poses = compute_joint_gradients(loss, theta_C, poses_C)
        theta_C -= eta * g_theta
        for k in range(N):
            poses_C[k] = list(g_poses[k])
            
    return theta_C, poses_C

# Standard helper definitions
def init_nerf(): return np.random.randn(1024)
def sample_so3(): return np.linalg.qr(np.random.randn(3,3))[0]
def sample_translation(): return np.random.randn(3)
def sample_focal(): return np.array([500.0, 500.0])
def render_image(theta, pose): return np.random.randn(256, 256, 3) # Placeholder for actual volume renderer [G]
def compute_gradients(loss, *params): return [np.zeros_like(p) for p in params] # Placeholder for autograd [G]
def compute_pose_gradients(loss, theta, R, t, xi): return np.zeros_like(R), np.zeros_like(t), 0.0 # Placeholder [G]
def compute_joint_gradients(loss, theta, poses): return np.zeros_like(theta), [np.zeros_like(p) for p in poses] # Placeholder [G]
def central_crop(img, scale):
    h, w = img.shape[:2]
    ch, cw = int(h*scale), int(w*scale)
    return img[h//2-ch//2:h//2+ch//2, w//2-cw//2:w//2+cw//2]
def bilinear_resize(img, target_size):
    return img # Placeholder for interpolation [G]
```

**Parameters:**
*   **Zoom parameter $\xi_k$:** Learnable intrinsic parameter. $\xi_k = 1$ for zoomed-out, $\xi_k > 1$ for zoomed-in [S1].
*   **Step size $\eta$:** Must satisfy $\eta \in (0, 1/L]$ where $L$ is the Lipschitz constant of the gradients [S1].
*   **PL constant $\mu$:** Positive constant defining the local strong convexity/PL condition [S1].
*   **Lipschitz constant $L$:** Positive constant such that $\|\nabla L_j(a) - \nabla L_j(b)\|_2 \le L\|a - b\|_2$ [S1].

**Edge Cases and Pitfalls:**
*   Simultaneous optimization of NeRF parameters and camera poses across all zoom levels is unstable; the three-phase schedule is required [S1].
*   Standard NeRF formulations assume fixed or small zoom-level perturbations. Significant magnification changes couple translation, scale, and focal length in an unidentifiable way, causing pose-free NeRFs to fail [S1].
*   Pose priming converges faster than random initialization because the initial error is $O(\delta^2)$ (crop misregistration) compared to $O(\sigma_{rand}^2)$ (random noise), where $\delta \ll \sigma_{rand}$ [S1].

## Operating characteristics
*   **Time Complexity:** The method requires three sequential optimization phases [S1]. Phase A scales with $N_{out}$. Phase B scales with $N_{in}$ and involves a cross-zoom matching step that is $O(N_{out} \cdot N_{in})$ if brute-force matching is used, though the source does not specify the exact complexity of the matching algorithm beyond MSE minimization [S1]. Phase C scales with $N$ [S1].
*   **Memory Complexity:** Requires storing the NeRF model and all camera poses [G].
*   **Performance:** MZEN outperforms ablations that skip Phase B and those that train only on zoomed-in images [S1]. It achieves stable training across multiple zoom levels without high-resolution images [S1].
*   **Strengths:** Does not require external pose initialization or high-resolution image pyramids. Handles non-overlapping zoomed-in and zoomed-out views [S1].
*   **Limitations:** Requires a rough initial estimate of the zoom parameter $\xi_k$ for each image [S1]. Assumes a single base focal length $f$ for all views [S1].
*   **When to use:** Industrial imaging systems (microscopes, inspection cameras, SEMs) where exact calibration is unavailable and the specimen stage moves only microns [S1].
*   **When not to use:** Not given in the sources.

## Background
MZEN was introduced in a 2026 paper published in *Machine Learning* (Vol. 115, Article 195) [S1]. It addresses limitations of Structure-from-Motion (SfM) in industrial settings where the specimen stage moves only microns and exact camera calibration is unavailable [S1]. It differs from CamP by assuming a single base focal length and modeling per-view magnification with a separate learnable zoom parameter $\xi_k$, rather than treating focal length as a perturbed parameter for every view [S1]. It also differs from Mip-NeRF and Zip-NeRF by not requiring large high-resolution images [S1].

## Sources
[S1] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
