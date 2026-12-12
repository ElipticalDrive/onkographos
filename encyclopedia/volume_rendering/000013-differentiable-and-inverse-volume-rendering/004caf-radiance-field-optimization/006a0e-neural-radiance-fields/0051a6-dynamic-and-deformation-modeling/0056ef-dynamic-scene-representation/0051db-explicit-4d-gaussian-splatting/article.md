# Explicit 4D Gaussian Splatting

Also called: Dynamic 3DGS with Keyframe Interpolation, Fully Explicit Dynamic Gaussian Splatting

## Overview
Explicit 4D Gaussian Splatting (Ex4DGS) is a dynamic scene rendering method that achieves memory efficiency and high rendering speeds by explicitly sampling Gaussian positions and rotations at sparse keyframes and interpolating them over time [S1]. It distinguishes itself from sibling methods like [GauFRe](15458-gaussian-deformation-field-gaufre.md) and [LGS](15777-light-weight-4d-gaussian-splatting-lgs.md) by avoiding continuous trajectory functions or neural deformation fields; instead, it relies on explicit keyframe storage and polynomial/quaternion interpolation, while automatically classifying Gaussians into static and dynamic categories to minimize storage overhead [S1].

## How it works
Ex4DGS builds on [Neural Radiance Fields](4972-neural-radiance-fields.md) principles via the differentiable rasterization of 3D Gaussians [S1]. The method separates the scene into static and dynamic Gaussians, storing temporal information only for dynamic Gaussians at sparse keyframes, while static Gaussians follow a linear motion model [S1].

### Inputs and Outputs
*   **Inputs:** A sequence of images (video) and an initial sparse 3D point cloud (typically from Structure-from-Motion, e.g., COLMAP) from the first frame [S1].
*   **Outputs:** A set of 3D Gaussians with parameters optimized for a specific time duration, capable of rendering novel views at any timestamp $t$ within the scene duration [S1].

### Data Structures
The scene is represented by a set of 3D Gaussians [S1]. Each Gaussian $G$ has the following attributes:
*   **Static Gaussian ($G_s$):**
    *   $x$: Pivot position (initial mean $\mu_0$).
    *   $d$: Translation vector.
    *   $\Sigma$: Covariance matrix (decomposed into scale $S$ and rotation $R$).
    *   $\sigma$: Density.
    *   $c$: Color (Spherical Harmonics coefficients).
*   **Dynamic Gaussian ($G_d$):**
    *   Keyframes $K = \{t \mid t = nI, n \in \mathbb{Z}, t \in T\}$, where $I$ is the time interval [S1].
    *   For each keyframe $n$:
        *   $p_n$: Position.
        *   $r_n$: Rotation (quaternion).
        *   $\alpha_n$: Opacity.
    *   Tangents $m_n$ are not stored explicitly but computed from neighbor positions [S1].

### Mathematical Preliminaries
The 3D Gaussian is defined as [S1]:
$$ G(x) = e^{-\frac{1}{2} (x-\mu)^\top \Sigma^{-1} (x-\mu)} $$
The covariance matrix $\Sigma$ is decomposed into scale $S$ and rotation $R$ as $\Sigma = R S S^\top R^\top$ [S1]. In camera coordinates, the projected covariance is $\Sigma' = J W \Sigma W^\top J^\top$, where $J$ is the Jacobian of the affine approximation of perspective projection and $W$ is the viewing transformation [S1]. The rendered color $C$ is computed via alpha blending [S1]:
$$ C=\sum_{i=1}^{N} T_i (1 - e^{-\sigma_i \delta_i })c_i, \quad T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j} $$
where $N$ is the number of visible Gaussians, $\delta_i$ is the interval along the ray, and $i,j$ denote depth order [S1].

### Algorithm Steps

1.  **Initialization:** Initialize all Gaussian points from the input point cloud as **static** [S1]. Assume linear motion for all points initially [S1].
2.  **Static Motion Model:** For a static Gaussian, the position $\mu(t)$ at time $t$ is calculated using normalized time $t' = t/l$, where $l$ is the scene duration [S1]:
    $$ \mu(t) = x + t' d $$
    where $x$ is the pivot position and $d$ is the translation vector [S1].
3.  **Progressive Training:**
    *   Start with an initial duration of 10 [S1].
    *   Increment the duration by the interval $I$ every 400 iterations [S1].
    *   When the duration increases, estimate new keyframe positions/rotations using linear regression on the last $\rho$ frames to share motion information [S1].
4.  **Static-to-Dynamic Conversion:**
    *   Measure motion in image space to avoid bias from distance [S1]. For a static Gaussian with translation $d$ and distance $\lambda$ from the camera at the last timestamp, calculate the metric: $\|d\| / \|\lambda\|^2$ [S1].
    *   Sort all Gaussians by this metric [S1].
    *   Convert the top $\eta$ percent (empirically $\eta=2$) into **dynamic** Gaussians [S1].
    *   For converted dynamic Gaussians:
        *   Estimate position $p_n$ at each keyframe using $x$ and $d$ [S1].
        *   Set rotation $r_n$ to the same value in all keyframes [S1].
        *   Initialize opacity to be visible in all keyframes [S1].
5.  **Dynamic Interpolation:** For a dynamic Gaussian at time $t$, determine the adjacent keyframes $n$ and $n+1$ where $n = \lfloor t/I \rfloor$ and $t' = (t - nI)/I$ [S1].
    *   **Position:** Use Cubic Hermite Interpolation (CHip) [S1]:
        $$ \mu(t) = CHip(p_n, m_n, p_{n+1}, m_{n+1}; t') $$
        where tangents are computed as $m_n = (p_{n+1} - p_{n-1})/(2I)$ and $m_{n+1} = (p_{n+2} - p_n)/(2I)$ [S1].
    *   **Rotation:** Use Spherical Linear Interpolation (Slerp) [S1]:
        $$ q(t) = Slerp(r_n, r_{n+1}; t') $$
        where $\cos \Omega = r_n \cdot r_{n+1}$ [S1].
    *   **Opacity:** Use a simplified Gaussian mixture model to handle appearance/disappearance [S1]:
        $$ \sigma_t(t) = \begin{cases} e^{-\frac{(t-a_{so})^2}{b_{so}}} & t < a_{so} \\ 1 & a_{so} \le t \le a_{of} \\ e^{-\frac{(t-a_{of})^2}{b_{fo}}} & t > a_{of} \end{cases} $$
        where $a_{so}, a_{of}$ are means and $b_{so}, b_{fo}$ are variances for the start and end of the Gaussian's visibility [S1].
6.  **Optimization:**
    *   Use differentiable rasterization with gradient backpropagation [S1].
    *   Losses: L1 loss and SSIM loss between rendered and ground truth images [S1].
    *   Regularization: Minimize $\|d\|$ for static points and $\|p_{n+1} - p_n\|$ for dynamic points (parameter 0.0001) [S1].
7.  **Pruning (Point Backtracking):**
    *   Calculate per-pixel error $E$ for pixel $k$:
        $$ E = \frac{\sum_{i} \sigma_i \times \prod_{j=1}^{i-1} (1 - \sigma_j) \times q_k}{\sum_{i} \sigma_i \times \prod_{j=1}^{i-1} (1 - \sigma_j)} $$
        where $q_k$ is the measured error in image space at pixel $k$, and $i,j$ denote the depth order of visible Gaussians at that pixel [S1].
    *   Calculate accumulated error $E_{total} = \sum_{v \in D} \frac{E_v}{|D|}$ over training views $D$ [S1].
    *   Prune Gaussians with error exceeding $E_{total}$ at pre-defined steps [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial.transform import Rotation

def cubic_hermite(p0, p1, m0, m1, t):
    """Cubic Hermite Interpolation for position. t in [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

def slerp(q0, q1, t):
    """Spherical Linear Interpolation for quaternions."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = np.dot(q0, q1)
    if dot < 0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return q0 + t * (q1 - q0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    s0 = np.sin((1 - t) * theta) / sin_theta
    s1 = np.sin(t * theta) / sin_theta
    return s0 * q0 + s1 * q1

def opacity_mixture(t, a_so, a_of, b_so, b_fo):
    """Simplified Gaussian mixture model for temporal opacity."""
    if t < a_so:
        return np.exp(-((t - a_so)**2) / b_so)
    elif t > a_of:
        return np.exp(-((t - a_of)**2) / b_fo)
    return 1.0

def get_dynamic_state(gaussian, time_t, interval):
    """Interpolate state for a dynamic Gaussian at time t."""
    n = int(time_t // interval)
    t_prime = (time_t - n * interval) / interval
    
    kf = gaussian['keyframes']
    p_n = kf[n]['p']
    p_n1 = kf[n+1]['p']
    
    # Compute tangents from neighbor keyframes [G]
    p_n1_prev = kf[n-1]['p'] if n > 0 else p_n
    p_n2 = kf[n+2]['p'] if n + 2 < len(kf) else p_n1
    m_n = (p_n1 - p_n1_prev) / (2 * interval)
    m_n1 = (p_n2 - p_n) / (2 * interval)
    
    pos = cubic_hermite(p_n, p_n1, m_n, m_n1, t_prime)
    rot = slerp(kf[n]['r'], kf[n+1]['r'], t_prime)
    alpha = opacity_mixture(time_t, gaussian['a_so'], gaussian['a_of'], gaussian['b_so'], gaussian['b_fo'])
    return pos, rot, alpha

def train_ex4dgs(images, initial_points, duration=300, interval=10, steps=400):
    """Simplified training loop implementing Ex4DGS steps."""
    gaussians = []
    for p in initial_points:
        gaussians.append({
            'type': 'static',
            'x': p.pos,
            'd': np.zeros(3),
            'S': p.scale,
            'R': p.rot,
            'sigma': p.density,
            'c': p.color,
            'lambda': 1.0,
            'metric': 0.0
        })
        
    current_duration = interval
    
    for step in range(steps):
        # Progressive Training
        if step % 400 == 0 and current_duration < duration:
            current_duration += interval
            # Re-estimate keyframes for dynamic points using linear regression on last rho frames [G]
            
        # Static-to-Dynamic Conversion
        if step % 1000 == 0:
            for g in gaussians:
                if g['type'] == 'static':
                    g['metric'] = np.linalg.norm(g['d']) / (g['lambda']**2)
            gaussians.sort(key=lambda x: x['metric'], reverse=True)
            num_dynamic = int(len(gaussians) * 0.02)
            for i in range(num_dynamic):
                g = gaussians[i]
                g['type'] = 'dynamic'
                g['keyframes'] = [{'p': g['x'] + t * g['d'], 'r': g['R'], 'alpha': 1.0} for t in range(0, current_duration, interval)]
                g['a_so'], g['a_of'] = 0, current_duration
                g['b_so'], g['b_fo'] = 1.0, 1.0
                
        # Render and Optimize
        # For each image in batch:
        #   For each timestamp t in image sequence:
        #     Get Gaussian states (interpolate if dynamic, linear if static)
        #     Rasterize
        #     Compute L1 + SSIM loss
        #     Backprop
        
        # Pruning
        if step % 500 == 0:
            # Compute E_total
            # Prune high error Gaussians
            pass
```

### Parameters
*   **Time Interval ($I$):** 10 [S1].
*   **Initial Duration:** 10 [S1].
*   **Duration Increment Step:** Every 400 iterations [S1].
*   **Dynamic Conversion Threshold ($\eta$):** 2% [S1].
*   **Regularization Parameters:** 0.0001 for both static ($\|d\|$) and dynamic ($\|p_{n+1} - p_n\|$) terms [S1].
*   **Optimizer:** RAdam [S1].

### Edge Cases and Pitfalls
*   **Disappearing/Reappearing Objects:** Self-occlusion can cause objects to disappear and reappear [S1]. Previous methods require multiple Gaussians for this, increasing memory [S1]. Ex4DGS handles this via the simplified Gaussian mixture model for opacity and point-backtracking to prune redundant points [S1].
*   **Sparse Point Clouds:** The progressive training scheme prevents falling into local minima when starting with few points [S1].
*   **Rotation Bias:** Linear interpolation of rotations causes bias; Slerp is used to avoid this [S1].

## Subtopics

### Gaussian Deformation Field (GauFRe)
Uses a neural network to predict deformation fields for Gaussians, allowing continuous motion modeling without explicit keyframes [S1]. Choose when motion is highly complex and non-linear, but expect higher memory usage compared to Ex4DGS [S1]. [Link](15458-gaussian-deformation-field-gaufre.md)

### Light-weight 4D Gaussian Splatting (LGS)
Focuses on reducing memory footprint by compressing temporal data [S1]. Choose when storage is the primary constraint, though it may sacrifice some rendering fidelity compared to explicit keyframe methods [S1]. [Link](15777-light-weight-4d-gaussian-splatting-lgs.md)

## Operating characteristics
*   **Time Complexity:** Rendering speed is comparable to static 3DGS, as interpolation is lightweight [S1]. Training time includes the overhead of keyframe management and progressive learning [S1].
*   **Memory Complexity:** Significantly reduced compared to storing full 3DGS for every frame [S1]. Only dynamic Gaussians store keyframe data; static Gaussians store only linear motion parameters [S1].
*   **Measured Performance:** 62 fps on a single NVIDIA 2080Ti GPU for 300-frame scenes with 1352×1014 resolution [S1].
*   **Strengths:** High rendering speed, low memory usage, handles sparse point clouds well, no need for auxiliary masks or supervision for static/dynamic separation [S1].
*   **Limitations:** Requires uniform keyframe intervals (assumption for simplicity), may struggle with very rapid, non-smooth motions if interval is too large [S1].

## Background
Ex4DGS was introduced in the paper "Fully Explicit Dynamic Gaussian Splatting" [S1]. It addresses the limitations of previous dynamic neural representations which suffer from slow rendering speeds and high memory costs due to the reliance on continuous trajectory functions or neural fields [S1]. The method leverages the differentiability of 3D Gaussian Splatting [13] and adapts keyframe interpolation techniques from computer graphics [16] to the 3DGS domain [S1].

## Sources
[S1] Fully Explicit Dynamic Gaussian Splatting, https://doi.org/10.52202/079017-0174, fetched 2026-10-26
