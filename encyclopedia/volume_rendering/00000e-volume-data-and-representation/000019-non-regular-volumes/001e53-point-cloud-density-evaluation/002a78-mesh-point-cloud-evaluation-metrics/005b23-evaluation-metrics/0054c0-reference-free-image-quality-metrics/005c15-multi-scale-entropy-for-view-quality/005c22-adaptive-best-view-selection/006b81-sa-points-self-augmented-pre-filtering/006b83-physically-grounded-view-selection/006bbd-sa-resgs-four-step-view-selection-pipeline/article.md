# SA-ResGS Four-Step View Selection Pipeline

Also called: SA-ResGS Fisher approximation, SA-ResGS view selection

## Overview
The SA-ResGS Four-Step View Selection Pipeline is a method for selecting the next-best-view (NBV) in active 3D Gaussian Splatting reconstruction that replaces the computationally expensive exhaustive evaluation of Fisher information with a sequential filtering process [S1]. It solves the bottleneck of per-Gaussian Fisher information computation across all candidate views by first narrowing the candidate set using dense correspondence and geometric prefiltering [S1]. Unlike the baseline FisherRF which evaluates all candidates, this pipeline achieves 55% faster view selection and 40% reduced end-to-end runtime on standard hardware, with only a modest increase in per-iteration GPU memory usage [S1].

## How it works
The pipeline operates on candidate camera poses and a current 3D Gaussian Splatting model [G]. It outputs a single selected view from the candidates [G].

### Inputs and Outputs
*   **Inputs**: Candidate camera poses (rotation $R$, translation $t$) and a current 3D Gaussian Splatting model [G].
*   **Outputs**: The chosen next view [G].

### Data Structures
*   **SA-Points**: A set of 3D points reconstructed from a training view and a rasterized extrapolated view [S1]. These points represent the scene geometry augmented with residual information [S1].

### Steps
1.  **Dense Correspondence Prediction**: Use the MASt3R model to predict dense 3D correspondences between the reference view and the extrapolated view [S1].
2.  **SA-Points Triangulation**: Reconstruct the Self-Augmented Points (SA-Points) by triangulating the corresponding points [S1].
3.  **Physically Grounded Prefiltering**: Filter the candidate views based on geometric dissimilarity relative to the SA-Points [S1]. For each candidate view, project the SA-Points into the camera frame. Compute a geometric dissimilarity score based on coverage or point density in the projected image [G]. Retain only the top-$k$ candidates to form the filtered set [G].
4.  **Fisher Computation on Filtered Views**: For each view in the filtered set, compute the D-optimal Fisher information matrix [S2, unofficial]. Select the view that maximizes the determinant of the Fisher information matrix [S2, unofficial]. If the filtered set is empty, fallback to the candidate with the highest geometric dissimilarity score [G].

### Parameters
*   **MASt3R Model**: Pre-trained dense correspondence network [S1].
*   **Prefilter Threshold/Count**: Number of views to retain after prefiltering. Not given in the sources.
*   **Fisher Criterion**: D-optimal (maximize determinant of Fisher information matrix) [S2, unofficial].

### Edge Cases and Pitfalls
*   **Empty Correspondence**: If MASt3R fails to find correspondences (e.g., in textureless regions), SA-Points may be sparse or empty [G].
*   **Degenerate Views**: Views with poor overlap with the reference view may be filtered out incorrectly if the dissimilarity metric is too aggressive [G].
*   **GPU Memory**: While memory usage increases modestly, large scenes with many Gaussians may still hit memory limits during Fisher computation [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def project_points(pts_world, R_c2w, t_c2w, fx, fy, cx, cy, img_w, img_h):
    """Project world-frame points into pixel coordinates."""
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w
    pts_cam = (R_w2c @ pts_world.T).T + t_w2c
    in_front = pts_cam[:, 2] > 0
    pts_cam = pts_cam[in_front]
    if len(pts_cam) == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty(0)
    u = fx * pts_cam[:, 0] / pts_cam[:, 2] + cx
    v = fy * pts_cam[:, 1] / pts_cam[:, 2] + cy
    u_int = np.round(u).astype(np.int32)
    v_int = np.round(v).astype(np.int32)
    in_bounds = (u_int >= 0) & (u_int < img_w) & (v_int >= 0) & (v_int < img_h)
    return np.stack([u_int[in_bounds], v_int[in_bounds]], axis=1), pts_cam[in_bounds, 2]

def sa_resgs_view_selection(v_candidates, gaussian_model, ref_view, ext_view, fx, fy, cx, cy, img_w, img_h, k):
    # Step 1: Dense Correspondence Prediction
    # Predict dense 3D correspondences between ref_view and ext_view using MASt3R [S1].
    # Implementation of MASt3R prediction is not given in the sources [G].
    p_corr = masts3r_predict_correspondences(ref_view, ext_view)

    # Step 2: SA-Points Triangulation
    # Reconstruct Self-Augmented Points P_SA from P_corr [S1].
    # Implementation of triangulation is not given in the sources [G].
    p_sa = triangulate_points(p_corr)

    # Step 3: Physically Grounded Prefiltering
    v_filtered = []
    for v in v_candidates:
        projected_uvs, _ = project_points(p_sa, v.R, v.t, fx, fy, cx, cy, img_w, img_h)
        score = len(projected_uvs)
        v_filtered.append((v, score))
    v_filtered.sort(key=lambda x: x[1], reverse=True)
    v_filtered = v_filtered[:k]

    # Step 4: Fisher Computation on Filtered Views
    best_view = None
    max_fisher_val = -float('inf')
    for v, _ in v_filtered:
        # Compute Fisher information for view v [S1]
        # Exact computation method is not given in the sources [G].
        f_v = compute_fisher_information(gaussian_model, v)
        det_f = np.linalg.det(f_v)
        if det_f > max_fisher_val:
            max_fisher_val = det_f
            best_view = v
    return best_view
```

## Subtopics

### NBV Pipeline Execution
A specific implementation of the SA-ResGS pipeline for active reconstruction of a rock dataset [S2, unofficial]. It loads a dataset and a rock PLY mesh, selects 4 seed views at azimuth angles 0°, 90°, 180°, and 270°, and trains a Gaussian model for 3,000 iterations [S2, unofficial]. It then greedily selects up to 50 additional views using the D-optimal Fisher information criterion, re-training for 1,000 iterations after each selection [S2, unofficial]. Results are saved to `test_runs/<run_id>/` and visualized using Viser at `http://localhost:8080` [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: The pipeline reduces the number of Fisher information computations from $O(|V_{cand}|)$ to $O(|V_{filt}|)$, where $|V_{filt}| \ll |V_{cand}|$ [S1]. The MASt3R and prefiltering steps add a fixed overhead, but the net result is a 55% faster view selection process [S1].
*   **Memory Complexity**: GPU memory usage increases modestly due to the storage of SA-Points and intermediate correspondence maps, but remains within standard limits for mid-range GPUs [S1].
*   **Performance**: On a mid-range GPU (38 TFLOPS fp32) with the Bonsai scene, the pipeline achieves a 40% reduction in end-to-end runtime compared to the baseline [S1].
*   **Strengths**: Significant speedup in view selection [S1].
*   **Limitations**: Relies on the accuracy of MASt3R for correspondence; performance may degrade in textureless or highly reflective regions [G].

## Background
The SA-ResGS framework was introduced to stabilize uncertainty quantification and enhance uncertainty-aware supervision for next-best-view selection in active scene reconstruction [S1]. It builds on the concept of Self-Augmented Points, which are reconstructed from a training view and a rasterized extrapolated view to mitigate bias in uncertainty estimates [S1]. The four-step pipeline was proposed to address the computational bottleneck of exhaustive Fisher evaluation in large-scale datasets [S1].

## Sources
[S1] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
[S2] snitch-99/3d_gs_nbv, https://github.com/snitch-99/3d_gs_nbv, fetched 2026-11-05 (unofficial)
