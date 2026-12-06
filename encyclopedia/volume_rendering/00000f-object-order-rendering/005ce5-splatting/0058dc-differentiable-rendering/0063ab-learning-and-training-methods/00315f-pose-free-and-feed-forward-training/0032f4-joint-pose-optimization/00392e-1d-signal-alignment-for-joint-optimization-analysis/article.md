# 1D Signal Alignment for Joint Optimization Analysis

Also called: 1D Signal Alignment, 1D Signal Alignment Pilot Study

## Overview
1D Signal Alignment is a simplified 1D counterpart to the 3D joint optimization of camera pose and scene reconstruction, used to analyze the effect of the signal spectrum on the convergence of joint alignment [S1][S2, unofficial]. It reduces the complex 3D problem into a 1D signal reconstruction task to isolate and study the "local phenomenon" of joint alignment, specifically how high-frequency components in the signal spectrum cause gradient noise and local optima traps [S1][S2, unofficial]. Unlike the full 3D method, this analysis provides a theoretical basis for why coarse-to-fine training schedules and Gaussian filtering are necessary to stabilize the optimization of relative pose differences [S1][S2, unofficial].

## How it works
The method constructs a 1D optimization problem that mimics the structure of 3D joint pose and appearance optimization. It involves estimating a signal and translation parameters to align translated versions of a ground truth signal.

### Inputs and Outputs
*   **Inputs:**
    *   $f_{GT}$: A target ground truth 1D signal, assumed to be continuous, bounded, and having finite support [S1][S2, unofficial].
    *   $f_1, f_2$: Two randomly translated versions of $f_{GT}$, defined as $f_1 = W_{1d}(f_{GT}, p_1)$ and $f_2 = W_{1d}(f_{GT}, p_2)$, where $p_1, p_2$ are known translation values [S1][S2, unofficial].
    *   $W_{1d}$: A signal translation operation defined as $W_{1d}(f, p)(x) = f(x - p)$ [S1][S2, unofficial].
*   **Outputs:**
    *   $g$: The estimated signal [S1][S2, unofficial].
    *   $q_1, q_2$: The estimated translation values [S1][S2, unofficial].
    *   $u$: The relative pose difference error, defined as $u = (p_1 - p_2) - (q_1 - q_2)$ [S1][S2, unofficial].

### Data Structures
The method operates on continuous 1D signals. In implementation, these are discretized into arrays.
*   **Signal Arrays:** $f_{GT}$, $f_1$, $f_2$, and $g$ are represented as arrays of floating-point values over a discrete domain $x$.
*   **Parameters:** $p_1, p_2, q_1, q_2$ are scalar floating-point values.

### Numbered Steps
1.  **Define Ground Truth and Translations:** Establish the ground truth signal $f_{GT}$ and generate two translated versions $f_1$ and $f_2$ using known translations $p_1$ and $p_2$.
2.  **Initialize Estimates:** Initialize the estimated signal $g$ (e.g., as a zero signal or a noisy version of $f_{GT}$) and the estimated translations $q_1, q_2$ (e.g., randomly or with small perturbations).
3.  **Compute Reconstruction Loss:** Calculate the 1D reconstruction loss $L_{1d}$ between the translated estimated signal and the target translated signals:
    $$ L_{1d}(g, q_1, q_2) = \sum_{i \in [1,2]} \int \| W_{1d}(g, q_i)(x) - f_i(x) \|^2 dx $$
    Substituting the translation definition and $f_i = W_{1d}(f_{GT}, p_i)$:
    $$ L_{1d}(g, q_1, q_2) = \sum_{i \in [1,2]} \int \| g(x) - f_{GT}(x - p_i + q_i) \|^2 dx $$
    [S1][S2, unofficial]
4.  **Optimize via Gradient Descent:** Iteratively update $g, q_1, q_2$ using gradient-based optimization to minimize $L_{1d}$. The loss achieves its optimum when $q_1 - q_2 = p_1 - p_2$ and $g = W_{1d}(f_{GT}, p_1 - q_1)$ [S1][S2, unofficial].
5.  **Analyze Gradient Behavior (Spectral Analysis):** The gradient of the loss with respect to the relative pose difference $u = (p_1 - p_2) - (q_1 - q_2)$ is given by:
    $$ \frac{d L_{1d}}{du} = \int \| \mathcal{F}[f_{GT}] \|^2 \cdot H(u, k) dk $$
    where $\mathcal{F}[f_{GT}]$ is the Fourier transform of $f_{GT}$, $k$ is the wavenumber, and $H(u, k) = 4\pi k \sin(2\pi k u)$ [S1][S2, unofficial].
6.  **Apply Gaussian Filtering (Mitigation):** To mitigate the sign-alternating issue in $H(u, k)$ caused by high-frequency components, apply a Gaussian filter $N$ to $f_{GT}$. This is equivalent to modulating $H$ by the Gaussian window in the frequency domain:
    $$ \frac{d \tilde{L}_{1d}}{du} = \int \| \mathcal{F}[f_{GT}] \|^2 \cdot \tilde{H}(u, k) dk $$
    where $\tilde{H}(u, k) = \| \mathcal{F}[N] \|^2 \cdot H(u, k)$ [S1][S2, unofficial].
7.  **Convergence Check:** With a Gaussian kernel variance set to 4, gradient descent converges to $u=0$ if the initial magnitude of $u$ is less than 6.0 [S1][S2, unofficial].

### Formulas and Definitions
*   **Translation Operator:** $W_{1d}(f, p)(x) = f(x - p)$ [S1][S2, unofficial].
*   **Loss Function:** $L_{1d}(g, q_1, q_2) = \sum_{i \in [1,2]} \int \| g(x) - f_{GT}(x - p_i + q_i) \|^2 dx$ [S1][S2, unofficial].
*   **Relative Pose Difference:** $u = (p_1 - p_2) - (q_1 - q_2)$ [S1][S2, unofficial].
*   **Unfiltered Gradient Kernel:** $H(u, k) = 4\pi k \sin(2\pi k u)$ [S1][S2, unofficial].
*   **Filtered Gradient Kernel:** $\tilde{H}(u, k) = \| \mathcal{F}[N] \|^2 \cdot H(u, k)$, where $N$ is a Gaussian kernel [S1][S2, unofficial].
*   **Optimum Condition:** $L_{1d}$ is minimized when $q_1 - q_2 = p_1 - p_2$ and $g = W_{1d}(f_{GT}, p_1 - q_1)$ [S1][S2, unofficial].

### Parameters
*   **Gaussian Kernel Variance:** The variance of the Gaussian kernel $N$ is set to 4 in the reported experiments [S1][S2, unofficial].
*   **Convergence Threshold:** The method converges to the global optimum ($u=0$) if the initial magnitude of $u$ is less than 6.0, given the Gaussian variance of 4 [S1][S2, unofficial].

### Edge Cases and Pitfalls
*   **High-Frequency Signals:** High-frequency signals with a spreading spectrum cause the sign of $H(u, k)$ to alternate as $k$ increases. This leads to large, noisy gradients, causing the optimization to get stuck in local optima [S1][S2, unofficial].
*   **Sign Alternation:** Without filtering, the gradient direction becomes unreliable for large $k$, preventing descent to $u=0$ [S1][S2, unofficial].
*   **Initial Pose Error:** If the initial magnitude of $u$ exceeds 6.0 (with variance 4), convergence to the global optimum is not guaranteed [S1][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.fft import fft, ifft, fftfreq
from scipy.signal import convolve

def gaussian_kernel_1d(size, variance):
    """
    Creates a 1D Gaussian kernel.
    :param size: Length of the kernel.
    :param variance: Variance of the Gaussian.
    :return: Normalized 1D Gaussian array.
    """
    x = np.arange(size) - size // 2
    kernel = np.exp(-x**2 / (2 * variance))
    return kernel / kernel.sum()

def w1d(f, p, x_coords):
    """
    Translates signal f by p.
    W_1d(f, p)(x) = f(x - p)
    :param f: Signal array.
    :param p: Translation value.
    :param x_coords: Array of x coordinates corresponding to f.
    :return: Translated signal array.
    """
    # Interpolate f at x - p
    # Assuming f is defined on x_coords
    target_x = x_coords - p
    # Simple linear interpolation for demonstration
    # In practice, use scipy.interpolate.interp1d
    interp_func = np.interp
    return interp_func(target_x, x_coords, f)

def compute_loss_1d(g, q1, q2, f1, f2, x_coords):
    """
    Computes L_1d(g, q1, q2).
    L_1d = sum_{i in [1,2]} || W_1d(g, qi)(x) - fi(x) ||^2
    """
    g_trans_1 = w1d(g, q1, x_coords)
    g_trans_2 = w1d(g, q2, x_coords)
    
    loss_1 = np.sum((g_trans_1 - f1)**2)
    loss_2 = np.sum((g_trans_2 - f2)**2)
    
    return loss_1 + loss_2

def compute_gradient_u_filtered(f_gt, q1, q2, p1, p2, variance=4.0, x_coords=None):
    """
    Computes the gradient of the filtered loss with respect to u.
    d L_tilde_1d / du = integral ||F[f_GT]||^2 * H_tilde(u, k) dk
    H_tilde(u, k) = ||F[N]||^2 * 4*pi*k * sin(2*pi*k*u)
    
    This is implemented in the frequency domain for efficiency.
    """
    if x_coords is None:
        # Assume uniform sampling for simplicity if not provided
        # In a real implementation, x_coords should be passed
        raise ValueError("x_coords must be provided for frequency domain analysis")
    
    dx = x_coords[1] - x_coords[0]
    N = len(f_gt)
    
    # Fourier Transform of f_GT
    F_f_gt = fft(f_gt)
    # Power spectrum
    power_spectrum = np.abs(F_f_gt)**2
    
    # Frequencies
    k = fftfreq(N, d=dx) # k is wavenumber/frequency
    
    # Gaussian Kernel in Frequency Domain
    # F[N] for Gaussian with variance sigma^2 is exp(-2*pi^2 * sigma^2 * k^2)
    # Note: The variance in spatial domain is sigma^2. 
    # The source sets variance of N to 4. Let's assume this is sigma^2.
    sigma_sq = variance
    F_N = np.exp(-2 * np.pi**2 * sigma_sq * k**2)
    H_tilde_modulator = np.abs(F_N)**2
    
    # H(u, k) = 4 * pi * k * sin(2 * pi * k * u)
    # u = (p1 - p2) - (q1 - q2)
    u = (p1 - p2) - (q1 - q2)
    
    H_uk = 4 * np.pi * k * np.sin(2 * np.pi * k * u)
    
    # Integrand
    integrand = power_spectrum * H_tilde_modulator * H_uk
    
    # Numerical integration (trapezoidal rule)
    gradient = np.trapz(integrand, k)
    
    return gradient

def optimize_1d_signal_alignment(f_gt, p1, p2, variance=4.0, lr=0.01, steps=1000):
    """
    Optimizes g, q1, q2 to align f1, f2 to f_gt.
    """
    # Discretize domain
    # Assume f_gt is given as an array on a uniform grid
    N = len(f_gt)
    x_coords = np.linspace(0, 1, N, endpoint=False) # Example domain [0, 1)
    dx = x_coords[1] - x_coords[0]
    
    # Generate f1, f2
    f1 = np.interp(x_coords - p1, x_coords, f_gt)
    f2 = np.interp(x_coords - p2, x_coords, f_gt)
    
    # Initialize g, q1, q2
    g = np.zeros(N) # Or some initial guess
    q1 = np.random.uniform(-1, 1)
    q2 = np.random.uniform(-1, 1)
    
    for step in range(steps):
        # Compute loss
        loss = compute_loss_1d(g, q1, q2, f1, f2, x_coords)
        
        # Compute gradients for q1, q2
        # dL/dq1 = -2 * sum( (g(x) - f1(x)) * d/dq1(g(x-p1+q1)) )
        # d/dq1(g(x-p1+q1)) = g'(x-p1+q1)
        # This requires numerical differentiation or automatic differentiation
        # For simplicity, we use a finite difference approximation for the gradient w.r.t q1, q2
        # and the analytical gradient for u if needed, but here we optimize q1, q2 directly.
        
        eps = 1e-5
        grad_q1 = (compute_loss_1d(g, q1 + eps, q2, f1, f2, x_coords) - loss) / eps
        grad_q2 = (compute_loss_1d(g, q1, q2 + eps, f1, f2, x_coords) - loss) / eps
        
        # Update q1, q2
        q1 -= lr * grad_q1
        q2 -= lr * grad_q2
        
        # Update g
        # dL/dg(x) = 2 * (g(x) - f1(x)) + 2 * (g(x) - f2(x)) ... wait, g is shifted
        # L = ||g(x) - f1(x)||^2 + ||g(x) - f2(x)||^2 ? No.
        # L = ||W(g, q1) - f1||^2 + ||W(g, q2) - f2||^2
        # dL/dg(x) = 2 * (W(g, q1)(x) - f1(x)) * d/dg(W(g, q1)(x)) + ...
        # W(g, q)(x) = g(x-q). So d/dg(y) W(g, q)(x) is delta(y - (x-q))
        # So dL/dg(y) = 2 * (g(y) - f1(y+q1)) + 2 * (g(y) - f2(y+q2))
        
        # Compute residuals
        g_trans_1 = w1d(g, q1, x_coords)
        g_trans_2 = w1d(g, q2, x_coords)
        
        res1 = g_trans_1 - f1
        res2 = g_trans_2 - f2
        
        # Gradient for g
        # We need to map residuals back to g's domain
        # g_trans_1[i] = g[i - q1/dx] approx
        # This is complex to implement without interpolation derivatives
        # [G] Using a simple gradient descent step on g based on interpolated residuals
        # In a real implementation, use autograd or explicit interpolation derivatives
        
        # Approximate gradient for g
        # dL/dg(x) = 2 * (g(x) - f1(x+q1)) + 2 * (g(x) - f2(x+q2))
        # Note: f1 is defined on x. f1(x) = f_gt(x-p1).
        # The term is g(x) - f1(x+q1) ? No.
        # L = sum (g(x) - f1(x+q1))^2 ? No.
        # L = sum (g(x-q1) - f1(x))^2
        # Let y = x-q1 => x = y+q1
        # L = sum (g(y) - f1(y+q1))^2
        # dL/dg(y) = 2 * (g(y) - f1(y+q1))
        
        # Interpolate f1 and f2 to the domain of g (shifted by q1, q2)
        # f1_target = f1 evaluated at x + q1
        f1_target = np.interp(x_coords + q1, x_coords, f1)
        f2_target = np.interp(x_coords + q2, x_coords, f2)
        
        grad_g = 2 * (g - f1_target) + 2 * (g - f2_target)
        
        g -= lr * grad_g
        
    return g, q1, q2, (p1 - p2) - (q1 - q2)
```

## Operating characteristics
*   **Time Complexity:** The optimization is iterative and depends on the number of gradient descent steps. The spectral analysis involves FFTs, which are $O(N \log N)$ for signal length $N$.
*   **Memory Complexity:** $O(N)$ for storing the signal arrays and their Fourier transforms.
*   **Strengths:** Provides a clear theoretical understanding of why joint optimization fails with high-frequency signals and why Gaussian filtering (or coarse-to-fine scheduling) works. It isolates the pose alignment problem from the scene reconstruction complexity.
*   **Limitations:** It is a 1D simplification and does not capture all aspects of 3D joint optimization (e.g., occlusion, complex geometry). Convergence is sensitive to the initial pose error; if $|u| > 6.0$ (with variance 4), convergence is not guaranteed.
*   **When to use:** Use this analysis to understand the convergence behavior of joint pose optimization methods and to justify the use of Gaussian filtering or multi-resolution training schedules. It is not a direct rendering method but an analytical tool.

## Background
The method originates from the paper "Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields" [S1][S2, unofficial]. It was introduced as a pilot study to analyze the effect of the signal spectrum on the joint optimization process of camera pose and scene reconstruction. The authors reduced the 3D problem to a 1D signal alignment problem to study the "local phenomenon" of joint alignment. The analysis showed that high-frequency signals cause gradient noise, leading to local optima, and that Gaussian filtering mitigates this by suppressing the sign-alternating behavior of the gradient kernel. This theoretical insight supports the use of coarse-to-fine training schedules in NeRF-like methods [S1][S2, unofficial].

## Sources
[S1] Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.1609/aaai.v38i2.27859, fetched 2026-10-26
[S2] Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2402.13252, fetched 2026-10-26 (unofficial)
