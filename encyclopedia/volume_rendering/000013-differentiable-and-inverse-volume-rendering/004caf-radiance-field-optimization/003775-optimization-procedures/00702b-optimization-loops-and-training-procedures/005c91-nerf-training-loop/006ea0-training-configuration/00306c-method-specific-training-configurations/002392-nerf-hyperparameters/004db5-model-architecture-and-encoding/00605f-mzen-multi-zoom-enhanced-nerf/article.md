# MZEN (Multi-zoom Enhanced NeRF)

Also called: Multi-zoom Enhanced NeRF

## Overview
MZEN is a framework for 3-D reconstruction from images with unknown camera poses that explicitly models optical zoom as a learnable intrinsic parameter and uses cross-zoom pose registration to align non-overlapping zoomed-in and zoomed-out views, enabling stable training across multiple zoom levels without high-resolution images or external pose initialization [S1]. Unlike Mip-NeRF, Zip-NeRF, and CamP which require large high-resolution images for image pyramids and rely on SfM-supplied poses, MZEN keeps every frame at native resolution and does not require external pose initialization [S1]. It is designed for industrial imaging systems (e.g., microscopes, SEMs) where exact calibration is unavailable and magnification changes significantly [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ images $\mathcal{I} = \{I_k\}_{k=1}^N$. The set is partitioned into $N_{out}$ zoomed-out images (indices $i=1 \dots N_{out}$) and $N_{in}$ zoomed-in images (indices $j=N_{out}+1 \dots N$) [S1]. Each image has a rough initial estimate of its zoom parameter $\xi_k$ (e.g., from a dial or apparent size) [S1].
*   **Outputs:** Optimized NeRF parameters $\Theta$, camera poses $\Pi = \{R_k, t_k, f, c, \xi_k\}_{k=1}^N$ [S1].

**Data Structures:**
*   **Camera Pose $\Pi_k$:** A tuple $(R_k, t_k, f, c, \xi_k)$ where:
    *   $R_k \in SO(3)$: Rotation matrix.
    *   $t_k \in \mathbb{R}^3$: Translation vector.
    *   $f = (f_x, f_y)$: Base focal length (shared across all views).
    *   $c = (c_x, c_y)$: Principal point (shared across all views).
    *   $\xi_k \ge 1$: Learnable zoom parameter for view $k$.
*   **Effective Intrinsic Matrix $K_{eff}^k$:**
    $$ K_{eff}^k = \text{diag}(\xi_k f_x, \xi_k f_y, 1) $$
    This differs from CamP, which treats focal length as a perturbed parameter for every view; MZEN assumes a single base focal length $f$ and models per-view magnification via $\xi_k$ [S1].

**Algorithm Steps:**
The training proceeds in three phases to ensure stability, as simultaneous optimization of NeRF and poses across all zoom levels is unstable [S1].

1.  **Phase A: Global Pose Bootstrap**
    *   Initialize zoom parameters for the $N_{out}$ most zoomed-out images at $\xi_i = 1$ [S1].
    *   Randomly initialize NeRF parameters $\Theta^{(A)}$, rotations $R_i$, translations $t_i$, and base focal length $f^{(A)}$ [S1].
    *   Withhold all zoomed-in images ($j > N_{out}$) [S1].
    *   Optimize $\Theta^{(A)}$, $R_i$, $t_i$, and $f^{(A)}$ by minimizing the coarse loss $L_{coarse}$ over the $N_{out}$ images [S1].
    *   Loss function:
        $$ L_{coarse} = \sum_{i=1}^{N_{out}} \| F_{\Theta^{(A)}}(\Theta^{(A)}, \Pi^{(A)}) - I_i \|_2^2 $$
        where $\Pi_i = (R_i, t_i, f, c, \xi_i)$ [S1].

2.  **Phase B: Zoom-in Pose Registration**
    *   Freeze NeRF parameters at $\Theta^{(A)}$ [S1].
    *   For each zoomed-in image $I_j$ ($j > N_{out}$):
        *   Find the best matching zoomed-out image $g^*(j)$ from the set of $N_{out}$ images [S1].
        *   Extract the central $1/\xi_j$ crop from the zoomed-out image $I_g$, bilinearly resize it to native resolution to create surrogate view $\tilde{I}_{g \to j}$ [S1].
        *   Find $g^*(j)$ that minimizes the RGB mean-squared error between $I_j$ and $\tilde{I}_{g \to j}$ [S1].
        *   **Pose Priming:** Initialize the pose for $I_j$ by copying $R$, $t$, and $f$ from the matched zoomed-out view $g^*(j)$ [S1].
        *   Optimize only $R_j$, $t_j$, and $\xi_j$ for image $j$ by minimizing $L_{pose}$ [S1]. Intrinsics $f, c$ remain fixed from the surrogate [S1].
        *   Loss function:
            $$ L_{pose} = \sum_{j=N_{out}+1}^{N} \| F_{\Theta^{(A)}}(\Theta^{(A)}, \Pi^{(B)}) - I_j \|_2^2 $$
            where $\Pi_j = (R_j, t_j, f, c, \xi_j)$ [S1].
    *   Output provisional full pose set $\Pi^{(B)} = \{\Pi_i^{(A)}\}_{i=1}^{N_{out}} \cup \{\Pi_j^{(B)}\}_{j=N_{out}+1}^{N}$ [S1].

3.  **Phase C: Joint Refinement**
    *   Unfreeze NeRF parameters (initialize $\Theta^{(C)} = \Theta^{(A)}$) [S1].
    *   Optimize NeRF parameters $\Theta^{(C)}$ jointly with all camera pose parameters (including all $\xi_k$) for all $N$ images [S1].
    *   Minimize the fine loss $L_{fine}$ to sharpen fine details and yield pixel-accurate poses [S1].
    *   Loss function:
        $$ L_{fine} = \sum_{k=1}^{N} \| F_{\Theta^{(C)}}(\Theta^{(C)}, \Pi^{(B)}) - I_k \|_2^2 $$
        [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mzen_train(images, initial_zoom_estimates, N_out, num_steps_a, num_steps_b, num_steps_c, eta):
    """
    images: List of N images (numpy arrays of shape HxWx3)
    initial_zoom_estimates: List of N floats (xi_k)
    N_out: Number of zoomed-out images
    num_steps_a, num_steps_b, num_steps_c: Iteration counts per phase
    eta: Step size satisfying eta in (0, 1/L]
    """
    N = len(images)
    f = np.array([1.0, 1.0])  # Base focal length (shared)
    c = np.array([0.5, 0.5])  # Principal point (shared)

    # Phase A: Global Pose Bootstrap
    theta = np.random.randn(192, 1)  # Initialize NeRF parameters Theta
    poses_a = []
    for i in range(N_out):
        R = np.eye(3)  # Initialize rotation R_i
        t = np.zeros(3)  # Initialize translation t_i
        xi = 1.0  # Initialize zoom xi_i = 1
        poses_a.append({'R': R, 't': t, 'f': f, 'c': c, 'xi': xi})

    for step in range(num_steps_a):
        loss = 0.0
        for i in range(N_out):
            rendered = volume_renderer(theta, poses_a[i])
            loss += np.mean((rendered - images[i]) ** 2)
        # Update theta and poses for zoomed-out images
        grad_theta = compute_gradients(loss, theta)
        theta -= eta * grad_theta
        for i in range(N_out):
            grad_pose = compute_gradients(loss, poses_a[i])
            poses_a[i]['R'] -= eta * grad_pose['R']
            poses_a[i]['t'] -= eta * grad_pose['t']
            poses_a[i]['f'] -= eta * grad_pose['f']

    theta_a = theta
    poses_a = poses_a

    # Phase B: Zoom-in Pose Registration
    poses_b = list(poses_a)
    for j in range(N_out, N):
        best_match_idx = -1
        min_mse = float('inf')

        for i in range(N_out):
            xi_j = initial_zoom_estimates[j]
            # Extract central 1/xi_j crop from ground truth zoomed-out image I_i
            crop = extract_center_crop(images[i], scale=1.0/xi_j)
            surrogate = bilinear_resize(crop, target_size=images[j].shape[:2])
            mse = np.mean((images[j] - surrogate) ** 2)
            if mse < min_mse:
                min_mse = mse
                best_match_idx = i

        match_pose = poses_a[best_match_idx]
        R_j = match_pose['R'].copy()
        t_j = match_pose['t'].copy()
        f_j = match_pose['f'].copy()
        c_j = match_pose['c'].copy()
        xi_j = initial_zoom_estimates[j]

        for step in range(num_steps_b):
            pose_j = {'R': R_j, 't': t_j, 'f': f_j, 'c': c_j, 'xi': xi_j}
            rendered = volume_renderer(theta_a, pose_j)
            loss_j = np.mean((rendered - images[j]) ** 2)
            # Optimize only R_j, t_j, xi_j
            grad_R = compute_gradients(loss_j, R_j)
            grad_t = compute_gradients(loss_j, t_j)
            grad_xi = compute_gradients(loss_j, xi_j)
            R_j -= eta * grad_R
            t_j -= eta * grad_t
            xi_j -= eta * grad_xi

        poses_b.append({'R': R_j, 't': t_j, 'f': f_j, 'c': c_j, 'xi': xi_j})

    # Phase C: Joint Refinement
    theta_c = theta_a
    poses_c = poses_b

    for step in range(num_steps_c):
        loss = 0.0
        for k in range(N):
            rendered = volume_renderer(theta_c, poses_c[k])
            loss += np.mean((rendered - images[k]) ** 2)
        # Joint update of theta and all poses
        grad_theta = compute_gradients(loss, theta_c)
        theta_c -= eta * grad_theta
        for k in range(N):
            grad_pose = compute_gradients(loss, poses_c[k])
            poses_c[k]['R'] -= eta * grad_pose['R']
            poses_c[k]['t'] -= eta * grad_pose['t']
            poses_c[k]['xi'] -= eta * grad_pose['xi']

    return theta_c, poses_c

def volume_renderer(theta, pose):
    # Differentiable volume renderer F_Theta
    # Returns rendered RGB image for given NeRF parameters and camera pose
    return np.random.randn(256, 256, 3)

def extract_center_crop(img, scale):
    h, w = img.shape[:2]
    ch, cw = int(h * scale), int(w * scale)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0+ch, x0:x0+cw]

def bilinear_resize(img, target_size):
    # Standard bilinear interpolation resize
    return np.array(Image.fromarray((img * 255).astype(np.uint8)).resize(target_size))

def compute_gradients(loss, param):
    # Placeholder for automatic differentiation framework
    return np.zeros_like(param)
```

**Parameters:**
*   $\xi_k$: Zoom parameter. $\xi_k=1$ for zoomed-out, $\xi_k > 1$ for zoomed-in. Initialized from camera dial or apparent size [S1].
*   $\eta$: Step size. Must satisfy $\eta \in (0, 1/L]$ where $L$ is the Lipschitz constant of the gradients [S1].
*   $\mu$: PL constant. Positive constant defining the local strong convexity/PL condition [S1].
*   $L$: Lipschitz constant. Positive constant such that $\|\nabla L_j(a) - \nabla L_j(b)\|_2 \leq L\|a - b\|_2$ [S1].

**Edge Cases and Pitfalls:**
*   Simultaneous optimization of NeRF parameters and camera poses across all zoom levels is unstable; the three-phase schedule is required [S1].
*   Standard NeRF formulations assume fixed or small zoom-level perturbations [S1]. When magnification changes significantly, these assumptions break down, coupling translation, scale, and focal length in an unidentifiable way, causing pose-free NeRFs to fail [S1].
*   Pose priming converges faster than random initialization because the initial error is $O(\delta^2)$ (crop misregistration) compared to $O(\sigma_{rand}^2)$ (random noise), where $\delta \ll \sigma_{rand}$ [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** MZEN outperforms ablations that skip Phase B (no cross-zoom surrogate matching/pose priming) and those that train only on zoomed-in images, as wide-field views provide necessary global constraints [S1].
*   **Strengths:** Does not require high-resolution images or external pose initialization (SfM) [S1]. Handles significant magnification changes [S1].
*   **Limitations:** Requires a split between zoomed-out and zoomed-in images [S1]. Relies on the assumption that zoomed-out images have reliably estimated poses [S1].
*   **When to use:** Industrial imaging systems (microscopes, SEMs) where exact calibration is unavailable and the specimen stage moves only microns [S1].
*   **When not to use:** When high-resolution image pyramids are available and poses are known (e.g., standard NeRF scenarios) [S1].

## Background
MZEN was introduced to address the limitations of standard NeRF formulations in industrial imaging settings where camera calibration is unknown and optical zoom varies significantly [S1]. It explicitly models optical magnification as a learnable intrinsic parameter and uses cross-zoom pose registration to align non-overlapping zoomed-in and zoomed-out views [S1]. The method was developed to enable stable, calibration-free multi-zoom reconstruction [S1].

## Sources
[S1] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
