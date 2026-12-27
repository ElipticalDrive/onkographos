# Explicit 4D Gaussian Splatting

Also called: Dynamic 3DGS with Keyframe Interpolation, Fully Explicit Dynamic Gaussian Splatting

## Overview
Explicit 4D Gaussian Splatting (Ex4DGS) is a dynamic scene rendering method that achieves memory efficiency and high rendering speeds by explicitly parameterizing the motion of 3D Gaussians through keyframe interpolation [S1]. Unlike implicit deformation fields or continuous trajectory functions that struggle with self-occlusion and disappearing objects, Ex4DGS separates Gaussians into static and dynamic categories, storing only sparse temporal states for dynamic primitives [S1]. It builds on [Neural Radiance Fields](4972-neural-radiance-fields.md) by utilizing differentiable rasterization, but replaces the neural deformation network with explicit polynomial and spherical interpolators to reconstruct continuous 4D motion from discrete keyframes [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- A set of input images (video frames) with known camera poses [S1].
- Initial 3D point cloud from Structure-from-Motion (e.g., COLMAP) from the first frame [S1].
- Hyperparameters: time interval $I$, initial duration $L_{init}$, duration increment step, dynamic conversion threshold $\eta$, regularization weight $\lambda_{reg}$, and number of frames $\rho$ for regression [S1].

**Outputs:**
- A set of 3D Gaussians, each characterized by:
  - Static Gaussians: pivot position $x$, translation vector $d$, scale $S$, rotation $R$, color $c$, and opacity $\sigma$ [S1].
  - Dynamic Gaussians: keyframe positions $p_n$, keyframe rotations $r_n$, scale $S$, color $c$, and opacity parameters for the Gaussian mixture model [S1].
- Rendered images for arbitrary timestamps $t \in [0, L]$ [S1].

### Data Structures
The scene is represented as a list of Gaussian primitives [S1]. Each primitive stores attributes based on its classification:

**Static Gaussian ($G_s$):**
- `pivot_position`: $\mathbf{x} \in \mathbb{R}^3$
- `translation_vector`: $\mathbf{d} \in \mathbb{R}^3$
- `scale`: $S \in \mathbb{R}^3$ (log-scale for optimization)
- `rotation`: $R \in \mathbb{R}^4$ (unit quaternion)
- `color`: $\mathbf{c} \in \mathbb{R}^3$ (or spherical harmonics coefficients)
- `opacity`: $\sigma \in \mathbb{R}$ (sigmoid parameter)

**Dynamic Gaussian ($G_d$):**
- `keyframes`: List of states at timestamps $t_n = nI$. Each keyframe state includes:
  - `position`: $\mathbf{p}_n \in \mathbb{R}^3$
  - `rotation`: $\mathbf{r}_n \in \mathbb{R}^4$ (unit quaternion)
  - `opacity_params`: $\{a_{so}, b_{so}, a_{of}, b_{fo}\}$ for the Gaussian mixture model [S1].
- `scale`: $S \in \mathbb{R}^3$
- `color`: $\mathbf{c} \in \mathbb{R}^3$

### Numbered Steps

1.  **Initialization**: Initialize all Gaussians from the input point cloud as **Static** [S1]. Set pivot position $\mathbf{x}$ to the initial 3D point, and translation vector $\mathbf{d}$ to zero [S1]. Set initial duration $L = L_{init}$ (default 10 frames) [S1].

2.  **Progressive Training**:
    - Train the model for a fixed number of iterations (400) using the current duration $L$ [S1].
    - Increment $L$ by the interval $I$ (default 10) [S1].
    - When $L$ increases, estimate new keyframe positions and rotations for existing dynamic Gaussians using linear regression over the last $\rho$ frames to share motion information [S1].

3.  **Static/Dynamic Separation**:
    - After initialization or at specific iterations, classify static Gaussians as dynamic based on motion magnitude [S1].
    - Calculate motion distance in image space: $m = \frac{\|\mathbf{d}\|}{\|\boldsymbol{\lambda}\|^2}$, where $\boldsymbol{\lambda}$ is the distance from the point to the camera at the last timestamp [S1].
    - Sort all static Gaussians by $m$. Convert the top $\eta$ percent (default $\eta=2\%$) to **Dynamic** Gaussians [S1].
    - For converted Gaussians:
        - Estimate position $\mathbf{p}_n$ at each keyframe using $\mathbf{x}$ and $\mathbf{d}$ [S1].
        - Set rotation $\mathbf{r}_n$ to the initial rotation for all keyframes [S1].
        - Initialize opacity parameters to make the Gaussian visible across all keyframes [S1].

4.  **Rendering at Time $t$**:
    - For each Gaussian, compute its state (position, rotation, opacity) at time $t$ using the appropriate interpolator [S1].
        - **Static**: Compute normalized time $t' = t/L$. Position $\boldsymbol{\mu}(t) = \mathbf{x} + t'\mathbf{d}$ [S1].
        - **Dynamic**: Determine keyframe index $n = \lfloor t/I \rfloor$ and local time $t' = (t - nI)/I$ [S1].
            - Compute tangents: $\mathbf{m}_n = \frac{\mathbf{p}_{n+1} - \mathbf{p}_{n-1}}{2I}$, $\mathbf{m}_{n+1} = \frac{\mathbf{p}_{n+2} - \mathbf{p}_n}{2I}$ [S1].
            - Position: $\boldsymbol{\mu}(t) = \text{CHip}(\mathbf{p}_n, \mathbf{m}_n, \mathbf{p}_{n+1}, \mathbf{m}_{n+1}; t')$ [S1].
            - Rotation: $\mathbf{q}(t) = \text{Slerp}(\mathbf{r}_n, \mathbf{r}_{n+1}; t')$ [S1].
            - Opacity: Compute $\sigma_t(t)$ using the Gaussian mixture model [S1].
    - Project the 3D Gaussian to 2D using the camera projection [S1]. The covariance matrix $\Sigma$ is decomposed into scale $S$ and rotation $R$ as $\Sigma = R S S^\top R^\top$ [S1].
    - Compute the 2D covariance in camera coordinates: $\Sigma' = J W \Sigma W^\top J^\top$, where $J$ is the Jacobian of the affine approximation of the perspective projection and $W$ is the viewing transformation [S1].
    - Render using alpha blending:
      $$ C = \sum_{i=1}^{N} T_i (1 - e^{-\sigma_i \delta_i}) c_i, \quad T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j} $$
      where $N$ is the number of visible Gaussians, $\delta_i$ is the depth interval, and $c_i$ is the color [S1].

5.  **Optimization**:
    - Compute loss $\mathcal{L} = \mathcal{L}_{L1} + \mathcal{L}_{SSIM}$ between rendered and ground truth images [S1].
    - Apply regularization: minimize $\|\mathbf{d}\|$ for static points and $\|\mathbf{p}_{n+1} - \mathbf{p}_n\|$ for dynamic points (weight 0.0001) [S1].
    - Update parameters using RAdam optimizer [S1].

6.  **Point Backtracking and Pruning**:
    - Calculate per-pixel error $E_k$ for each pixel $k$:
      $$ E_k = \frac{\sum_{i} \sigma_i \times \prod_{j=1}^{i-1} (1 - \sigma_j) \times q_k}{\sum_{i} \sigma_i \times \prod_{j=1}^{i-1} (1 - \sigma_j)} $$
      where $q_k$ is the measured error (L1/SSIM) at pixel $k$, and the sum/product is over visible Gaussians $i$ at depth order [S1].
    - Compute accumulated error $E_{total} = \sum_{v \in D} \frac{E_v}{|D|}$ over training views $D$ [S1].
    - Prune Gaussians with accumulated error exceeding $E_{total}$ at pre-defined steps [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial.transform import Rotation

def cubic_hermite(p0, m0, p1, m1, t):
    """Cubic Hermite Interpolation for position. t in [0, 1]"""
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

def slerp(q0, q1, t):
    """Spherical Linear Interpolation for quaternions. t in [0, 1]"""
    dot = np.dot(q0, q1)
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    if sin_omega < 1e-6:
        return q0 + t * (q1 - q0)
    scale0 = np.sin((1.0 - t) * omega) / sin_omega
    scale1 = np.sin(t * omega) / sin_omega
    return scale0 * q0 + scale1 * q1

def gaussian_mixture_opacity(t, a_so, b_so, a_of, b_fo):
    """Simplified Gaussian mixture model for opacity."""
    if t < a_so:
        return np.exp(-((t - a_so)**2) / b_so)
    elif a_so <= t <= a_of:
        return 1.0
    else:
        return np.exp(-((t - a_of)**2) / b_fo)

class Gaussian:
    def __init__(self, is_static, pivot=None, translation=None, 
                 keyframes=None, opacity_params=None, scale=None, rot=None, color=None, opacity_param=None):
        self.is_static = is_static
        self.pivot = pivot
        self.translation = translation
        self.keyframes = keyframes
        self.opacity_params = opacity_params
        self.scale = scale
        self.rot = rot
        self.color = color
        self.opacity_param = opacity_param

    def get_state(self, t, L, I):
        if self.is_static:
            t_prime = t / L
            pos = self.pivot + t_prime * self.translation
            rot = self.rot
            op = self.opacity_param
        else:
            n = int(t // I)
            t_prime = (t - n * I) / I
            
            p_n = self.keyframes[n].pos
            p_n1 = self.keyframes[n+1].pos
            
            if n > 0:
                p_n1_prev = self.keyframes[n-1].pos
                m_n = (p_n1 - p_n1_prev) / (2 * I)
            else:
                p_n2 = self.keyframes[n+2].pos
                m_n = (p_n2 - p_n) / (2 * I)
                
            if n+2 < len(self.keyframes):
                p_n2 = self.keyframes[n+2].pos
                m_n1 = (p_n2 - p_n1) / (2 * I)
            else:
                p_n1_prev = self.keyframes[n-1].pos
                m_n1 = (self.keyframes[n+1].pos - p_n1_prev) / (2 * I)

            pos = cubic_hermite(p_n, m_n, p_n1, m_n1, t_prime)
            
            r_n = self.keyframes[n].rot
            r_n1 = self.keyframes[n+1].rot
            rot = slerp(r_n, r_n1, t_prime)
            
            a_so, b_so, a_of, b_fo = self.opacity_params
            op = gaussian_mixture_opacity(t, a_so, b_so, a_of, b_fo)
            
        return pos, rot, op

def compute_distance_to_camera(point, camera_pose):
    """Compute Euclidean distance from point to camera origin."""
    cam_origin = camera_pose[:3, 3]
    return np.linalg.norm(point - cam_origin)

def compute_loss(rendered, ground_truth):
    """Compute L1 and SSIM loss between rendered and ground truth images."""
    l1 = np.mean(np.abs(rendered - ground_truth))
    # SSIM computation omitted for brevity; standard implementation used [S1]
    return l1

def update_parameters(gaussians, gradients):
    """Update Gaussian attributes using RAdam optimizer steps."""
    for g in gaussians:
        if g.is_static:
            g.pivot -= gradients['pivot']
            g.translation -= gradients['translation']
        else:
            for kf in g.keyframes:
                kf.pos -= gradients['pos']
                kf.rot -= gradients['rot']

def estimate_keyframes(static_gaussian, L, I):
    """Estimate keyframe positions/rotations via linear regression over last rho frames."""
    # Linear regression over last rho frames to share motion information [S1]
    # Returns list of keyframe objects with pos and rot
    pass

def init_opacity_params():
    """Initialize opacity parameters to make Gaussian visible across all keyframes."""
    return (0.0, 1.0, L, 1.0)

def prune_gaussians(gaussians, images, poses, L, I):
    """Prune Gaussians with accumulated error exceeding E_total."""
    # Calculate E_k and E_total per step [S1]
    pass

def train_ex4dgs(images, poses, initial_points, I=10, L_init=10, eta=0.02, max_iterations=10000, prune_step=1000):
    gaussians = []
    for p in initial_points:
        g = Gaussian(is_static=True, pivot=p.pos, translation=np.zeros(3), 
                     rot=p.rot, scale=p.scale, color=p.color, opacity_param=1.0)
        gaussians.append(g)
        
    L = L_init
    
    for iteration in range(max_iterations):
        if iteration % 400 == 0 and iteration > 0:
            L += I
            for g in gaussians:
                if not g.is_static:
                    g.keyframes = estimate_keyframes(g, L, I)
            
        metrics = []
        for g in gaussians:
            if g.is_static:
                lambda_dist = compute_distance_to_camera(g.pivot, poses[-1])
                metric = np.linalg.norm(g.translation) / (lambda_dist**2)
                metrics.append((g, metric))
        
        metrics.sort(key=lambda x: x[1], reverse=True)
        num_dynamic = int(len(metrics) * eta)
        
        for i in range(num_dynamic):
            g, _ = metrics[i]
            g.is_static = False
            g.keyframes = estimate_keyframes(g, L, I)
            g.opacity_params = init_opacity_params()
            
        rendered_images = []
        for img_idx, (img, pose) in enumerate(zip(images, poses)):
            if img_idx < L:
                states = [g.get_state(img_idx, L, I) for g in gaussians]
                # Render loop omitted; uses differentiable rasterization [S1]
                pass
        
        loss = compute_loss(rendered_images, images[:L])
        
        reg_loss = 0
        for g in gaussians:
            if g.is_static:
                reg_loss += np.linalg.norm(g.translation)
            else:
                for k in range(len(g.keyframes)-1):
                    reg_loss += np.linalg.norm(g.keyframes[k+1].pos - g.keyframes[k].pos)
        reg_loss *= 0.0001
        
        total_loss = loss + reg_loss
        
        # Backprop and update gradients omitted; uses RAdam [S1]
        
        if iteration % prune_step == 0:
            prune_gaussians(gaussians, images, poses, L, I)
```

### Parameters
- **Time Interval ($I$)**: 10 frames [S1].
- **Initial Duration ($L_{init}$)**: 10 frames [S1].
- **Duration Increment Step**: 400 iterations [S1].
- **Dynamic Conversion Threshold ($\eta$)**: 2% [S1].
- **Regularization Weight**: 0.0001 for both static ($\|\mathbf{d}\|$) and dynamic ($\|\mathbf{p}_{n+1} - \mathbf{p}_n\|$) [S1].
- **Optimizer**: RAdam [S1].
- **$\rho$**: Number of frames used for linear regression when extending duration (Not given in the sources).

### Edge Cases and Pitfalls
- **Self-occlusion/Disappearing Objects**: Previous methods require multiple Gaussians for objects that disappear and reappear. Ex4DGS handles this via the simplified Gaussian mixture model for opacity and point-backtracking to prune redundant points [S1].
- **Boundary Conditions for Interpolation**: The tangent calculation for CHip requires neighbors ($n-1, n+2$). At the start or end of the keyframe sequence, forward or backward differences must be used, or padding added [S1].
- **Sparse Point Clouds**: The progressive training scheme is specifically designed to prevent falling into local minima when starting with sparse point clouds from the first frame [S1].

## Operating characteristics
- **Rendering Speed**: 62 fps on a single NVIDIA 2080Ti GPU for 300-frame scenes with 1352×1014 resolution [S1].
- **Memory Efficiency**: Significantly lower storage and memory size compared to methods storing dense temporal information or using auxiliary encoding modules [S1].
- **Training Time**: Includes preprocessing and accumulated training phases [S1].
- **Strengths**: High rendering speed (preserves 3DGS speed), memory efficiency, handles self-occlusion better than trajectory-based methods, works with sparse initial point clouds [S1].
- **Limitations**: Requires uniform keyframe intervals for simplicity (though this can be relaxed), relies on explicit storage of keyframes which may grow with scene duration [S1].
- **When to Use**: Dynamic novel view synthesis where real-time rendering speed and memory efficiency are critical, and scenes contain objects with complex motions including self-occlusion [S1].
- **When Not to Use**: Scenes with extremely long durations where storing many keyframes becomes prohibitive, or if non-uniform temporal sampling is required without modification [S1].

## Background
Explicit 4D Gaussian Splatting (Ex4DGS) was introduced to address the limitations of existing dynamic 3D Gaussian Splatting methods, which either rely on implicit deformation fields (slower rendering) or continuous trajectory functions (struggle with self-occlusion) [S1]. The method builds on the differentiable rasterization of 3D Gaussian Splatting [13] and integrates keyframe-based interpolation techniques from computer graphics [16]. It was validated on the Neural 3D Video dataset [7] and the Technicolor dataset [20] [S1].

## Sources
[S1] Fully Explicit Dynamic Gaussian Splatting, https://doi.org/10.52202/079017-0174, fetched 2026-10-26
