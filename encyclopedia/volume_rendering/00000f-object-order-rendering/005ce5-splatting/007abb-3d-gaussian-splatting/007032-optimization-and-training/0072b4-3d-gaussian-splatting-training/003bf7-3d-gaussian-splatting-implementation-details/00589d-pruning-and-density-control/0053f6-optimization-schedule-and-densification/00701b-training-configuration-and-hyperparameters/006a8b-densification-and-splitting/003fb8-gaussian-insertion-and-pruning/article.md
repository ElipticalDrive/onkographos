# Gaussian Insertion and Pruning

Also called: Monocular Gaussian Initialization

## Overview
Gaussian Insertion and Pruning is a density control strategy for 3D Gaussian Splatting SLAM that manages the Gaussian population during optimization to capture newly visible scene elements and remove geometrically unstable outliers [S1, unofficial]. It differs from static densification methods by integrating insertion and pruning directly into the keyframe-based optimization loop, using rendered depth and visibility checks to maintain a coherent 3D structure without requiring strong external priors [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Current keyframe window $W_k$, rendered depth map $D$, current Gaussian set $\mathcal{G}$, and iteration counters [S1, unofficial].
- **Outputs:** Updated Gaussian set $\mathcal{G}'$ with new Gaussians inserted and unstable ones pruned [S1, unofficial].

**Data Structures:**
- **Keyframe Window $W_k$:** A fixed-size buffer of recent keyframes [S1, unofficial].
- **Gaussian Attributes:** Each Gaussian $g_i$ has mean $\mu_i$, covariance $\Sigma_i$, opacity $\alpha_i$, and color $c_i$ [G].
- **Visibility Counter:** A count of how many frames in $W_k$ have observed a specific Gaussian [S1, unofficial].
- **Incorrect Depth Estimates:** In monocular settings, rendered depth may be inaccurate [S1, unofficial].
- **Window Size:** Pruning only occurs when $W_k$ is full [S1, unofficial].

**Parameters:**
- **Depth Variance Scaling:** $\sigma_D$ (standard deviation of depth noise/uncertainty) [G].
- **Insertion Variance Factors:** 0.2 for pixels with depth, 0.5 for unobserved regions [S1, unofficial].
- **Pruning Thresholds:**
  - Opacity threshold: 0.7 [S1, unofficial].
  - Visibility threshold: Unobserved by at least 3 other frames [S1, unofficial].
  - Age threshold: Gaussians inserted within the last 3 keyframes [S1, unofficial].

**Steps:**
1. **Initialization of New Gaussians:** At every keyframe, insert new Gaussians to capture newly visible scene elements [S1, unofficial]. If depth measurements are available, initialize Gaussian means $\mu_W$ by back-projecting the depth [S1, unofficial]. In the monocular case, render the depth map $D$ for the current frame [S1, unofficial]. For each pixel $p$ where depth $D_p$ exists, sample depth from a normal distribution $N(D_p, 0.2\sigma_D)$ [S1, unofficial]. For pixels without depth estimates (unobserved regions), calculate $\hat{D}$ as the median of $D$ and sample depth from $N(\hat{D}, 0.5\sigma_D)$ [S1, unofficial]. Initialize $\mu_W$ at the sampled depths [S1, unofficial].
2. **Visibility-Based Pruning (Conditional):** Only perform this step once the keyframe window $W_k$ is full [S1, unofficial]. For each Gaussian $g_i$ inserted within the last 3 keyframes, count the number of frames in $W_k$ where $g_i$ was observed [S1, unofficial]. If $g_i$ is unobserved by at least 3 other frames, mark $g_i$ for pruning [S1, unofficial].
3. **Opacity-Based Pruning:** For all Gaussians in $\mathcal{G}$, if opacity $\alpha_i < 0.7$, mark $g_i$ for pruning [S1, unofficial].
4. **Execution:** Remove all marked Gaussians from $\mathcal{G}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class Gaussian:
    def __init__(self, mean, covariance, opacity, color):
        self.mean = mean
        self.covariance = covariance
        self.opacity = opacity
        self.color = color
        self.insertion_keyframe_id = None

def gaussian_insertion_and_pruning(keyframe_window, current_frame_id, gaussians, sigma_D, max_window_size):
    new_gaussians = []
    # [G] Standard 3DGS initialization for scale and rotation not detailed in source
    default_covariance = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    default_color = [0.5, 0.5, 0.5]

    # Render depth map for current frame
    depth_map = render_depth(current_frame_id, gaussians)

    # Calculate median depth for unobserved regions
    valid_depths = [d for row in depth_map for d in row if d is not None]
    median_depth = compute_median(valid_depths) if valid_depths else 0.0

    # Insert new Gaussians based on depth
    for y in range(len(depth_map)):
        for x in range(len(depth_map[0])):
            depth_val = depth_map[y][x]
            if depth_val is not None:
                sampled_depth = random.gauss(depth_val, 0.2 * sigma_D)
                mean_3d = back_project(x, y, sampled_depth)
            else:
                sampled_depth = random.gauss(median_depth, 0.5 * sigma_D)
                mean_3d = back_project(x, y, sampled_depth)

            new_gaussian = Gaussian(mean=mean_3d, covariance=default_covariance, opacity=0.1, color=default_color)
            new_gaussian.insertion_keyframe_id = current_frame_id
            new_gaussians.append(new_gaussian)

    gaussians.extend(new_gaussians)

    # Pruning
    to_prune = set()

    # Only perform visibility-based pruning once the keyframe window is full
    if len(keyframe_window) >= max_window_size:
        for g in gaussians:
            # Opacity-based pruning
            if g.opacity < 0.7:
                to_prune.add(g)
                continue

            # Visibility-based pruning for recent Gaussians
            if (current_frame_id - g.insertion_keyframe_id) <= 3:
                observation_count = 0
                for kf in keyframe_window:
                    if is_observed(g, kf):
                        observation_count += 1
                unobserved_count = len(keyframe_window) - observation_count
                if unobserved_count >= 3:
                    to_prune.add(g)

    gaussians = [g for g in gaussians if g not in to_prune]
    return gaussians

def render_depth(frame_id, gaussians):
    # [G] Standard depth rasterization returning a 2D array of depth values or None
    return [[None for _ in range(100)] for _ in range(100)]

def compute_median(values):
    if not values: return 0.0
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0

def back_project(x, y, depth):
    # [G] Inverse camera projection to 3D coordinates
    return (x * depth, y * depth, depth)

def is_observed(gaussian, keyframe):
    # A Gaussian is marked visible if used in rasterization and ray's accumulated alpha < 0.5
    # [G] Requires checking rasterization buffers or re-rendering visibility flags
    return gaussian.visible_in(keyframe)
```

**Edge Cases and Pitfalls:**
- **Incorrect Depth Estimates:** In monocular settings, rendered depth may be inaccurate [S1, unofficial]. The variance initialization ($0.2\sigma_D$ and $0.5\sigma_D$) accounts for this, but incorrect depth can lead to Gaussians being placed in empty space, requiring pruning [S1, unofficial].
- **Window Size:** Pruning only occurs when $W_k$ is full [S1, unofficial]. If the window is not full, unstable Gaussians may persist, potentially causing artifacts [S1, unofficial].
- **Visibility Definition:** The definition of "observed" (accumulated $\alpha < 0.5$) handles occlusions but requires careful implementation of the rasterization pass to track this metric [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Effectively removes geometrically unstable Gaussians in SLAM scenarios without requiring strong priors [S1, unofficial]. Handles monocular depth uncertainty through variance-based initialization [S1, unofficial].
- **Limitations:** Pruning is delayed until the keyframe window is full, which may allow temporary accumulation of outliers [S1, unofficial].
- **When to Use:** Not given in the sources [S1, unofficial].

## Background
Gaussian Insertion and Pruning was introduced in "Gaussian Splatting SLAM" (2023) as a method to maintain a coherent 3D structure during simultaneous localization and mapping using 3D Gaussian Splatting [S1, unofficial]. The method is particularly relevant for monocular SLAM, where depth information is estimated rather than measured [S1, unofficial].

## Sources
[S1] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
