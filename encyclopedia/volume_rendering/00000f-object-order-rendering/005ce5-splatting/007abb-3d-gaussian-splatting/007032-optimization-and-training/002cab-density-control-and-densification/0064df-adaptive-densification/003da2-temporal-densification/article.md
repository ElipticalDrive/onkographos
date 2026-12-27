# Temporal Densification

Also called: Temporal Splitting

## Overview
Temporal densification is a strategy for dynamically adjusting the number and distribution of 3D Gaussians during optimization by analyzing the variation of rendering error across time segments defined by keyframes [S1]. It addresses the problem of Gaussians failing to capture motion or appearance changes in dynamic scenes, where static spatial densification alone leads to artifacts or insufficient detail [S1].

## How it works
**Inputs:**
- A set of 3D Gaussians $\mathcal{G}$ [S1].
- A sequence of training images (frames) indexed by time $t$ [G].
- For each Gaussian $g$, a set of keyframes $\{t_i^g\}$ that divide the frame sequence into segments [S1].
- If a Gaussian has only one keyframe $t_0^g$, the segment is $t_0^g \le t$ [S1].
- Rendering error $e_{g,I}$ for each Gaussian $g$ and image $I$ [S1].
- Number of projected pixels $N_{g,I}^p$ for each Gaussian $g$ and image $I$ [S1].
- Weights $w_{g,I}$ per image [S1].
- Thresholds: $\tau_{time}$ (temporal variation threshold), $l_{seg}$ (minimum segment length) [S1].
- Neighbor count $K=10$ [S1].

**Outputs:**
- A modified set of Gaussians $\mathcal{G}'$ with some Gaussians split into two new Gaussians [S1].
- Updated keyframe sets for the affected Gaussians [S1].

**Data Structures:**
- Each Gaussian $g$ stores:
  - Position $\mathbf{p}_g$, scale $\mathbf{s}_g$, rotation $\mathbf{q}_g$, opacity $\alpha_g$, color/features [G].
  - List of keyframes $T_g = [t_0^g, t_1^g, \dots, t_m^g]$ [S1].
  - Precomputed or cached error statistics per segment [S1].

**Steps:**

1. **Segment Definition:** For each Gaussian $g$, identify its keyframes $t_i^g$ [S1]. These define segments $[t_i^g, t_{i+1}^g)$ [S1]. If only one keyframe exists, the single segment is $t_0^g \le t$ [S1].

2. **Normalized Error Calculation:** For each image $I$ where Gaussian $g$ is projected, compute the normalized image error:
   $$ \bar{e}_{g,I} = \frac{e_{g,I}}{N_{g,I}^p} \quad (24) $$
   This normalizes the error by the number of projected pixels, ignoring variations due to projected area size [S1].

3. **Weighted Mean and Standard Deviation:** For each segment of Gaussian $g$, compute the weighted mean normalized error $\bar{e}_g$ and the standard deviation $\sigma_{\bar{e}_g}$ using the weights $w_{g,I}$:
   $$ \bar{e}_g = \frac{\sum_{I \in \mathcal{I}_{seg}} \bar{e}_{g,I} w_{g,I}}{\sum_{I \in \mathcal{I}_{seg}} w_{g,I}} \quad (25) $$
   $$ \sigma_{\bar{e}_g} = \sqrt{\frac{\sum_{I \in \mathcal{I}_{seg}} \bar{e}_{g,I}^2 w_{g,I}}{\sum_{I \in \mathcal{I}_{seg}} w_{g,I}} - \bar{e}_g^2} \quad (26) $$
   where $\mathcal{I}_{seg}$ is the set of images in the current segment [S1]. Note that these statistics are indexed by segment, though the source omits the segment index for clarity [S1].

4. **Variation Ratio:** Calculate the variation ratio for the segment:
   $$ \rho_g = \frac{\sigma_{\bar{e}_g}}{\bar{e}_g} \quad (27) $$
   This ratio captures the relative variation of error within the segment [S1].

5. **Split Criterion:** If the ratio $\rho_g$ of at least one segment for Gaussian $g$ exceeds the threshold $\tau_{time}$, mark Gaussian $g$ for splitting [S1]. Additionally, if any of Gaussian $g$'s $K=10$ nearest neighbors satisfies the above criterion, also mark Gaussian $g$ for splitting to account for Gaussians in uniformly colored areas near moving edges [S1].

6. **Keyframe Update:** For each marked Gaussian $g$, find the image $I^*$ that maximizes the error $e_{g,I}$ within the current segments [S1]. Determine the new keyframe position $t_{new}$: if $I^*$ corresponds to the left keyframe of a segment, set $t_{new}$ to the midpoint of that segment; otherwise, set $t_{new}$ to the time index of $I^*$ [S1]. Insert $t_{new}$ into the keyframe list $T_g$ [S1]. Do not add a new keyframe if the resulting segments would be smaller than length $l_{seg}$ [S1].

7. **Splitting:** Perform the actual split of the marked Gaussians along the direction of the first moment of the error covariance (Eq. 23 in [S1]), triggered by the temporal criterion [S1].

8. **Interleaving:** To avoid conflicts with spatial densification, temporal densification is interleaved with spatial densification, alternating every 2 epochs [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_knn(g, K, all_gaussians):
    """Return IDs of K nearest neighbors by Euclidean distance [G]."""
    dists = []
    for other in all_gaussians:
        if other.id == g.id:
            continue
        d = math.sqrt(sum((p1 - p2)**2 for p1, p2 in zip(g.position, other.position)))
        dists.append((d, other.id))
    dists.sort(key=lambda x: x[0])
    return [nid for _, nid in dists[:K]]

def split_gaussian(g, direction):
    """Duplicate Gaussian, halve scale along direction, shift positions by ±δ along direction [G]."""
    g1 = copy(g)
    g2 = copy(g)
    # Halve scale along the split axis
    g1.scale = [s / 2.0 if i == direction else s for i, s in enumerate(g.scale)]
    g2.scale = [s / 2.0 if i == direction else s for i, s in enumerate(g.scale)]
    # Shift positions along split direction
    delta = g.scale[direction] / 2.0
    g1.position = [p1 + delta * d for p1, d in zip(g.position, direction)]
    g2.position = [p1 - delta * d for p1, d in zip(g.position, direction)]
    return g1, g2

def temporal_densification(gaussians, frames, keyframes, errors, proj_pixels, weights, tau_time, l_seg, K=10):
    """
    gaussians: List of Gaussian objects with .id, .position, .scale attributes
    frames: List of frame objects with .t (time) and .idx (index) attributes
    keyframes: Dict mapping Gaussian ID to list of frame time indices
    errors: Dict mapping (Gaussian ID, Frame Index) to error value e_g,I
    proj_pixels: Dict mapping (Gaussian ID, Frame Index) to N_g,I^p
    weights: Dict mapping (Gaussian ID, Frame Index) to w_g,I
    tau_time: Threshold for variation ratio
    l_seg: Minimum segment length
    K: Number of KNN neighbors
    """
    to_split = set()
    new_keyframes = {}

    for g in gaussians:
        g_id = g.id
        g_kfs = sorted(keyframes[g_id])
        if not g_kfs:
            continue

        # Define segments
        segments = []
        for i in range(len(g_kfs) - 1):
            segments.append((g_kfs[i], g_kfs[i+1]))
        if len(g_kfs) == 1:
            segments.append((g_kfs[0], float('inf')))

        max_rho = 0.0
        max_error_frame = None
        max_error_val = -1.0
        split_needed = False

        for t_start, t_end in segments:
            seg_frames = [f for f in frames if t_start <= f.t < t_end]
            if not seg_frames:
                continue

            e_norms = []
            ws = []
            for f in seg_frames:
                key = (g_id, f.idx)
                if key in errors:
                    e = errors[key]
                    n = proj_pixels[key]
                    w = weights[key]
                    if n > 0:
                        e_norms.append(e / n)
                        ws.append(w)
                        if e > max_error_val:
                            max_error_val = e
                            max_error_frame = f

            if not e_norms:
                continue

            sum_w = sum(ws)
            if sum_w == 0:
                continue

            # Match Eq. 26 exactly
            mean_e = sum(e * w for e, w in zip(e_norms, ws)) / sum_w
            sum_sq = sum(w * e**2 for e, w in zip(e_norms, ws)) / sum_w
            var_e = sum_sq - mean_e**2
            std_e = math.sqrt(max(0.0, var_e))

            rho = std_e / mean_e if mean_e > 0 else 0.0
            if rho > max_rho:
                max_rho = rho

            if rho > tau_time:
                split_needed = True
                break

        if split_needed:
            to_split.add(g_id)
        else:
            neighbors = get_knn(g, K, gaussians)
            for nb_id in neighbors:
                if nb_id in to_split:
                    to_split.add(g_id)
                    break

        if max_error_frame is not None:
            new_t = None
            for t_start, t_end in segments:
                if t_start <= max_error_frame.t < t_end:
                    if max_error_frame.t == t_start:
                        new_t = (t_start + t_end) / 2.0
                    else:
                        new_t = max_error_frame.t
                    break

            if new_t is not None:
                for t_start, t_end in segments:
                    if t_start <= new_t < t_end:
                        if (new_t - t_start >= l_seg) and (t_end - new_t >= l_seg):
                            if g_id not in new_keyframes:
                                new_keyframes[g_id] = []
                            new_keyframes[g_id].append(new_t)
                        break

    for g_id in to_split:
        g = gaussians[g_id]
        # Split along the first moment of the error covariance [G]
        split_gs = split_gaussian(g, direction=0)
        if g_id in new_keyframes:
            keyframes[g_id].extend(new_keyframes[g_id])
            keyframes[g_id].sort()
        # Replace g with split_gs in gaussians list and update their keyframes [G]
```

## Subtopics

### Temporal-Aware Density Control
An extension of multi-view densification and pruning to the temporal dimension to handle short-lived Gaussians [S2, unofficial]. It divides the sequence into temporal bins, samples one camera from each non-empty bin, and subsamples candidates to match the camera budget [S2, unofficial]. This ensures short-lived Gaussians are observed during density control even if visible in only a small part of the sequence, preventing incorrect densification or pruning [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Computing errors and statistics for all Gaussians across all frames is $O(|\mathcal{G}| \cdot |\mathcal{I}|)$ [S1]. KNN queries add overhead [S1]. Interleaving with spatial densification every 2 epochs reduces frequency [S1].
- **Memory Complexity:** Requires storing error statistics and keyframes for each Gaussian [S1].
- **Strengths:** Explicitly models temporal error variation [S1].
- **Limitations:** Requires careful tuning of $\tau_{time}$ and $l_{seg}$ [S1]. Interleaving with spatial densification adds complexity [S1].

## Background
Temporal densification was introduced in "Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion" [S1]. It addresses the limitations of static 3D Gaussian Splatting in dynamic scenes [S1].

## Sources
[S1] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
[S2] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)
