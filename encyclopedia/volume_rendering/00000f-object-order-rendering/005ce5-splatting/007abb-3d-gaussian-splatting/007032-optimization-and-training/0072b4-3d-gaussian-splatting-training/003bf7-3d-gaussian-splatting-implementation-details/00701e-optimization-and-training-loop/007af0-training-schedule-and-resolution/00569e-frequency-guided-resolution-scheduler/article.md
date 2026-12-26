# Frequency Guided Resolution Scheduler

Also called: Frequency-based resolution scheduling

## Overview
A strategy to schedule rendering resolution throughout optimization by distributing steps based on frequency energy, reducing optimization complexity [S1]. It sets apart from naive multi-resolution training by using Fourier domain analysis to determine the precise iteration count for each resolution level, ensuring that low-frequency components are stabilized before high-frequency details are introduced, thereby avoiding aliasing artifacts associated with simple spatial downsampling [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Total optimization steps $S$; set of training views $\{I_n\}_{n=1}^N$; current resolution dimensions $(H, W)$; downsampling factors $r_1, ..., r_m$ (where $r_m$ is the max factor) [S1].
*   **Outputs:** A schedule mapping each iteration $k \in [1, S]$ to a rendering resolution $r(k)$ [S1].

**Data Structures:**
*   Frequency Energy Map: A scalar value $\mathcal{X}(F)$ representing the total energy of the frequency domain representation of the training views [S1].
*   Resolution Schedule: A function or array defining the resolution for each step [S1].

**Numbered Steps:**

1.  **Compute Total Frequency Energy:**
    For each training view $I_n$ of size $(H, W)$, compute its Discrete Fourier Transform (DFT) $F_n = DFT(I_n)$ [S1]. Calculate the total frequency energy $\mathcal{X}(F)$ of the full-resolution training data:
    $$ \mathcal{X}(F) = \frac{1}{N} \sum_{n=1}^{N} \sum_{i=1}^{h} \sum_{j=1}^{w} ||F_n(i, j)||^2 $$
    where $N$ is the number of training views, and $h, w$ are the height and width of the full-resolution images [S1].

2.  **Determine Maximal Downsampling Factor ($r_m$):**
    Select the largest downsampling factor $r_m$ such that the frequency energy of the downsampled view $F_{r_m}$ satisfies:
    $$ \mathcal{X}(F_{r_m}) = \frac{1}{a} \mathcal{X}(F) $$
    where $a$ is a hyperparameter controlling the starting significance level for the lowest resolution. The default value for $a$ is 4 [S1].
    *Note:* To avoid aliasing issues from simple spatial downsampling, the downsampled images $I_{r}$ should be generated using anti-aliasing methods (e.g., low-pass filtering followed by cropping and scaling) before computing $F_r$ [S1].

3.  **Sample Intermediate Energy Levels:**
    Linearly sample intermediate frequency energy values $\mathcal{X}(F_{r_1}), ..., \mathcal{X}(F_{r_{m-1}})$ between $\mathcal{X}(F)$ and $\mathcal{X}(F_{r_m})$ [S1]. Solve for the corresponding downsampling factors $r_1, ..., r_{m-1}$ such that $\mathcal{X}(F_{r_i})$ matches the sampled energy levels [S1]. The factors $r_1, ..., r_m$ must be monotonically increasing [S1].

4.  **Calculate Switch Iterations:**
    For each downsampling factor $r_i$, calculate the iteration index $s_{r_i}$ where the resolution switches from $r_i$ to $r_{i-1}$ (with $r_0 = 1$ representing full resolution) [S1]. The switch occurs at:
    $$ s_{r_i} = S \cdot \frac{\mathcal{X}(F_{r_i})}{\mathcal{X}(F)} $$
    This formula distributes $S \cdot f(F, F_{r_i})$ iterations to the higher resolution, where $f(F, F_{r_i}) = 1 - \frac{\mathcal{X}(F_{r_i})}{\mathcal{X}(F)}$ represents the proportion of high-frequency information [S1]. Specifically, the resolution increases from $(H/r_i, W/r_i)$ to $(H/r_{i-1}, W/r_{i-1})$ at iteration $s_{r_i}$ [S1].

5.  **Interpolate Resolution for Each Step:**
    For any iteration $k$, determine the current resolution $r(k)$ by interpolating between the inverse squares of the adjacent downsampling factors $r_i$ and $r_{i-1}$ based on the iteration index relative to $s_{r_i}$ and $s_{r_{i-1}}$ [S1]. The resolution $r(k)$ is interpolated with the inverse square of $r_i$ and $r_{i-1}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_frequency_energy(images):
    """Computes total frequency energy X(F) for a list of training views."""
    total = 0.0
    N = len(images)
    for img in images:
        fft_img = np.fft.fft2(img)
        total += np.sum(np.abs(fft_img)**2)
    return total / N

def anti_alias_downsample(img, r):
    """Anti-aliasing downsampling via frequency domain: center crop FFT, scale by 1/r^2, IFFT."""
    fft_img = np.fft.fft2(img)
    H, W = fft_img.shape
    new_H, new_W = int(H / r), int(W / r)
    start_h, start_w = (H - new_H) // 2, (W - new_W) // 2
    cropped = fft_img[start_h:start_h+new_H, start_w:start_w+new_W]
    scaled = cropped / (r * r)
    return np.real(np.fft.ifft2(scaled))

def get_energy_for_r(images, r):
    """Computes X(F_r) for a given downsampling factor r."""
    total = 0.0
    for img in images:
        downsampled = anti_alias_downsample(img, r)
        fft_d = np.fft.fft2(downsampled)
        total += np.sum(np.abs(fft_d)**2)
    return total / len(images)

def find_r_for_energy(images, target_energy, full_energy, low=1.0, high=10.0, steps=50):
    """Binary search for downsampling factor r that yields target_energy."""
    for _ in range(steps):
        mid = (low + high) / 2
        e = get_energy_for_r(images, mid)
        if e > target_energy:
            low = mid
        else:
            high = mid
    return (low + high) / 2

def frequency_guided_resolution_scheduler(total_steps, training_views, hyperparameter_a=4, num_levels=4):
    """Generates resolution schedule r(k) for k in [1, total_steps]."""
    full_energy = compute_frequency_energy(training_views)
    target_energy_rm = full_energy / hyperparameter_a
    
    # Linearly sample energy targets between full energy and target_energy_rm
    energy_targets = np.linspace(full_energy, target_energy_rm, num_levels)
    r_factors = []
    for e_target in energy_targets:
        r_factors.append(find_r_for_energy(training_views, e_target, full_energy))
        
    # r_factors is sorted ascending: [r_0=1, r_1, ..., r_m]
    # Compute switch points s_{r_i} for i=1..m
    switch_points = []
    for i in range(1, len(r_factors)):
        s_i = total_steps * (energy_targets[i] / full_energy)
        switch_points.append((s_i, i))
    switch_points.sort(key=lambda x: x[0])
    
    schedule = []
    for k in range(1, total_steps + 1):
        # Find interval index
        interval_idx = 0
        for idx, (s_val, r_idx) in enumerate(switch_points):
            if k < s_val:
                break
            interval_idx = idx + 1
            
        if interval_idx == 0:
            r_curr = r_factors[-1]
        elif interval_idx == len(switch_points):
            r_curr = r_factors[0]
        else:
            # Interpolate between r_factors[-interval_idx] and r_factors[-interval_idx-1]
            r_low = r_factors[-interval_idx]
            r_high = r_factors[-interval_idx-1]
            s_low = switch_points[interval_idx-1][0]
            s_high = switch_points[interval_idx][0]
            
            inv_sq_low = 1.0 / (r_low * r_low)
            inv_sq_high = 1.0 / (r_high * r_high)
            t = (k - s_low) / (s_high - s_low)
            inv_sq_curr = inv_sq_low + t * (inv_sq_high - inv_sq_low)
            r_curr = 1.0 / np.sqrt(inv_sq_curr)
        schedule.append(r_curr)
    return schedule
```

**Parameters:**
*   $a$: Hyperparameter controlling the starting significance level for the lowest resolution. Default value: 4 [S1].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Simple spatial downsampling (e.g., center cropping) can cause aliasing issues that disturb recoverable low-frequency components and introduce artifacts [S1]. The method requires anti-aliasing downsampling (e.g., low-pass filtering before downsampling) to correctly estimate frequency energy [S1].
*   **Precision:** The interpolation of resolution factors should be handled carefully to avoid discontinuities. The inverse square interpolation is specified to ensure smooth transitions [S1].

## Operating characteristics
*   **Time Complexity:** Reduces overall optimization time by reducing the number of high-resolution steps [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Significantly reduces optimization time while maintaining or improving quality [S1].
*   **Strengths:** Reduces optimization complexity by adaptively distributing steps based on frequency information [S1].
*   **Limitations:** Requires computation of frequency energy for training views, which may add overhead to the initialization phase [S1].
*   **When to use:** When optimizing 3DGS and seeking to reduce training time without sacrificing quality [S1].
*   **When not to use:** When the training views are not representative of the full frequency content or when anti-aliasing is not feasible [S1].

## Background
*   **Origin:** Introduced in DashGaussian [S1].
*   **History:** Developed to address the high computational cost of 3D Gaussian Splatting optimization by leveraging frequency domain analysis to guide resolution scheduling [S1].
*   **Usage:** Used in 3DGS optimization pipelines to accelerate training [S1].

## Sources
[S1] DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds, https://doi.org/10.1109/cvpr52734.2025.01041, fetched 2026-10-31
