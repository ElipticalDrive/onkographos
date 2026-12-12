# SA-Points Generation

Also called: SA-Points, Self-Augmented Points generation, Self-augmented Points

## Overview
SA-Points Generation creates geometry-consistent 3D point clouds from a single reference view by triangulating dense correspondences between that view and a rendered extrapolated view [S1]. It solves the problem of estimating surface-aware scene coverage in sparse, wide-baseline settings [S1]. Unlike sibling methods that rely on monocular depth estimates or require multiple input views, SA-Points leverages the generalization capability of foundational 3D models (MASt3R) and the geometric consistency of a current 3D Gaussian Splatting (3DGS) model to produce scale-consistent, surface-aware geometry [S1].

## How it works
**Inputs:**
- Reference image $I_r$ and its camera pose $T_r = [R_r | t_r]$ [S1].
- Perturbation vector $\Delta t$ for the extrapolated pose [S1].
- Pretrained MASt3R model for dense correspondence prediction [S1].
- Camera intrinsics (typically from COLMAP) [S1].
- Current 3DGS model parameters [S1].
- Reprojection error threshold $\tau$ [S1].

**Outputs:**
- A set of 3D points $\{X_i\}$ representing the Self-Augmented Points (SA-Points) [S1].

**Data Structures:**
- 2D correspondences: A set of pairs $\{(p_r^i, p_e^i)\}$, where $p_r^i$ is a 2D point in $I_r$ and $p_e^i$ is its corresponding 2D point in the extrapolated image $I_e$ [S1].
- Projection matrices: $P_r$ and $P_e$ derived from poses $T_r$ and $T_e$ respectively, combined with camera intrinsics [S1].
- 3D Points: $X_i$ in homogeneous coordinates [S1].

**Steps:**
1. **Render Extrapolated View:** Using the current 3DGS model, render an extrapolated image $I_e$ from a perturbed camera pose $T_e = [R_r | t_r + \Delta t]$ [S1].
2. **Predict Dense Correspondences:** Use the pretrained MASt3R model to predict dense 2D correspondences $\{(p_r^i, p_e^i)\}$ between $I_r$ and $I_e$ [S1]. MASt3R is robust to moderate viewpoint changes and produces contextually meaningful matches despite minor geometric distortions in the 3DGS rendering [S1].
3. **Triangulate SA-Points:** For each correspondence pair $(p_r^i, p_e^i)$, triangulate the 3D point $X_i$ using projection matrices $P_r$ and $P_e$ derived from $T_r$ and $T_e$ with camera intrinsics (e.g., from COLMAP) [S1].
4. **Filter by Reprojection Error:** Calculate the reprojection error $\varepsilon^i$ for each triangulated point $X_i$ [S1]. Retain points where $\varepsilon^i < \tau$; discard points where $\varepsilon^i \ge \tau$ [S1].

**Formulas:**
The reprojection error $\varepsilon^i$ is defined as [S1]:

$$
\varepsilon^i = \frac{1}{2} \left( \| p_r^i - \pi(P_r X_i) \|_2 + \| p_e^i - \pi(P_e X_i) \|_2 \right)
$$

Where:
- $\| \cdot \|_2$ is the $L_2$ norm in pixel space [S1].
- $\pi(\cdot)$ is the projection function mapping 3D points to 2D image coordinates [S1].
- $P_r, P_e$ are the projection matrices for the reference and extrapolated views [S1].
- $X_i$ is the triangulated 3D point [S1].
- $p_r^i, p_e^i$ are the original 2D correspondences [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_sa_points(reference_image, reference_pose, perturbation_delta_t,
                       current_3dgs_model, mast3r_model, camera_intrinsics,
                       reprojection_threshold):
    # Step 1: Construct extrapolated pose T_e = [R_r | t_r + delta_t]
    R_r = reference_pose[:3, :3]
    t_r = reference_pose[:3, 3]
    t_e = [t_r[0] + perturbation_delta_t[0], t_r[1] + perturbation_delta_t[1], t_r[2] + perturbation_delta_t[2]]
    extrapolated_pose = [
        [R_r[0][0], R_r[0][1], R_r[0][2], t_e[0]],
        [R_r[1][0], R_r[1][1], R_r[1][2], t_e[1]],
        [R_r[2][0], R_r[2][1], R_r[2][2], t_e[2]],
        [0, 0, 0, 1]
    ]

    # Render extrapolated image I_e using 3DGS (step not detailed in sources)
    extrapolated_image = render_3dgs(current_3dgs_model, extrapolated_pose, camera_intrinsics)

    # Predict dense correspondences using MASt3R (step not detailed in sources)
    correspondences = mast3r_model.predict_correspondences(reference_image, extrapolated_image)

    # Construct projection matrices P = K * [R | t]
    P_r = matrix_multiply(camera_intrinsics, extract_top_3_rows(reference_pose))
    P_e = matrix_multiply(camera_intrinsics, extract_top_3_rows(extrapolated_pose))

    sa_points = []

    for p_r, p_e in correspondences:
        # Step 3: Triangulate 3D point X_i
        X_i = triangulate_3d_point(p_r, p_e, P_r, P_e)

        # Step 4: Calculate reprojection error
        p_r_reprojected = project_to_2d(X_i, P_r)
        p_e_reprojected = project_to_2d(X_i, P_e)

        error_r = l2_norm(p_r, p_r_reprojected)
        error_e = l2_norm(p_e, p_e_reprojected)

        epsilon_i = 0.5 * (error_r + error_e)

        if epsilon_i < reprojection_threshold:
            sa_points.append(X_i)

    return sa_points

def extract_top_3_rows(pose):
    return [pose[0], pose[1], pose[2]]

def matrix_multiply(A, B):
    # A is 3x3, B is 3x4 -> returns 3x4
    C = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    for i in range(3):
        for j in range(4):
            C[i][j] = sum(A[i][k] * B[k][j] for k in range(3))
    return C

def triangulate_3d_point(p_r, p_e, P_r, P_e):
    # Linear triangulation (DLT)
    u_r, v_r = p_r[0], p_r[1]
    u_e, v_e = p_e[0], p_e[1]

    # Build 4x4 matrix A for Ax = 0
    A = [[0]*4 for _ in range(4)]
    # View 1 equations: u*P3 - P1 = 0, v*P3 - P2 = 0
    A[0] = [u_r * P_r[2][j] - P_r[0][j] for j in range(4)]
    A[1] = [v_r * P_r[2][j] - P_r[1][j] for j in range(4)]
    # View 2 equations
    A[2] = [u_e * P_e[2][j] - P_e[0][j] for j in range(4)]
    A[3] = [v_e * P_e[2][j] - P_e[1][j] for j in range(4)]

    # Solve homogeneous system Ax=0 via SVD to find X_h [G]
    X_h = solve_homogeneous_system(A)
    return [X_h[0]/X_h[3], X_h[1]/X_h[3], X_h[2]/X_h[3]]

def solve_homogeneous_system(A):
    # Standard SVD-based least squares solver [G]
    return [0, 0, 0, 1]

def project_to_2d(X, P):
    X_h = [X[0], X[1], X[2], 1]
    p_h = [sum(P[i][j] * X_h[j] for j in range(4)) for i in range(3)]
    return [p_h[0]/p_h[2], p_h[1]/p_h[2]]

def l2_norm(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2)**0.5
```

**Parameters:**
- $\Delta t$: Translation perturbation magnitude. Not given in the sources.
- $\tau$: Reprojection error threshold. Not given in the sources.
- MASt3R: Pretrained model for dense correspondence. Default in [S1].

**Edge Cases and Pitfalls:**
- **Rendering Noise:** Since triangulation occurs during training, the 3DGS model may be fitting to sparse/incomplete geometry, causing rendering noise in $I_e$ [S1]. The reprojection error filter is critical to discard geometrically inconsistent points arising from this noise [S1].
- **Scale Consistency:** The method produces scale-consistent geometry from a single image, avoiding the scale ambiguity often associated with monocular depth estimates [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Produces scale-consistent, surface-aware geometry from a single image without requiring multi-view input or monocular depth estimates [S1]. Robust to moderate viewpoint changes and minor geometric distortions [S1].
- **Limitations:** Relies on the quality of the current 3DGS model for rendering $I_e$ and the accuracy of MASt3R for correspondences [S1].
- **When to use:** In sparse, wide-baseline settings for active scene reconstruction where surface-aware coverage estimation is needed [S1].
- **When not to use:** Not given in the sources.

## Background
SA-Points Generation was introduced in the SA-ResGS (Self-augmented Residual 3D Gaussian Splatting) framework [S1]. It is designed to stabilize uncertainty quantification and enhance uncertainty-aware supervision for Next-Best-View selection in active scene reconstruction [S1]. The method addresses the lack of learning signals in underrepresented regions within sparse, wide-baseline settings [S1]. It builds on the concept of physically grounded view selection using surface coverage [S1].

## Sources
[S1] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
