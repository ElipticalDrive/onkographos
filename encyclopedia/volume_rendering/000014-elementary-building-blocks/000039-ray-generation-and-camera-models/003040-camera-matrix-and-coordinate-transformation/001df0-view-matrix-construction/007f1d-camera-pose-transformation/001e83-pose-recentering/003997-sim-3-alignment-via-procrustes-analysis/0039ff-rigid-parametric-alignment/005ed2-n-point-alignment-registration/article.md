# N-Point Alignment Registration

Also called: Automatic n-point alignment, Least-square approximation registration

## Overview
N-Point Alignment Registration is an automatic tool that aligns source and destination objects by finding a transformation that minimizes the error between corresponding landmarks [S1]. It solves the problem of registering volumetric objects when manual transformation is difficult, using a least-square approximation based on user-specified points [S1]. It differs from its parent [Rigid Parametric Alignment](8609-rigid-parametric-alignment.md) by relying on explicit landmark correspondences rather than closed-form SVD minimization of reprojection error, and from [Iterative Closest Point (ICP)](10563-iterative-closest-point-icp.md) by requiring manual point selection rather than automatic nearest-neighbor matching [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ corresponding landmark points in the source object ($P_{source} = \{p_{s,i}\}_{i=1}^N$) and the destination object ($P_{dest} = \{p_{d,i}\}_{i=1}^N$), where $N \ge 4$ [S1].
*   **Outputs:** A transformation matrix $T$ that aligns the source to the destination [S1].

**Data Structures:**
*   Landmarks are stored as 3D coordinates [G]. The source and destination sets must have equal cardinality $N$ [S1].

**Steps:**
1.  Identify at least four corresponding landmarks in both the source and destination objects [S1].
2.  Compute the transformation using the least-square approximation method based on the specified landmarks [S1]. The standard implementation uses the Kabsch algorithm to minimize the root-mean-square deviation between the centered point sets [G].
3.  Construct the homogeneous transformation matrix from the computed rotation and translation components [G].

**Parameters:**
*   **Minimum landmarks:** 4 corresponding points are required [S1].
*   **Landmark count:** More landmarks specified result in a better fit [S1].

**Pitfalls:**
*   Precision depends on the accuracy of landmark placement [G].
*   Degenerate configurations (e.g., collinear or coplanar landmarks) can cause numerical instability in the covariance matrix [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def n_point_alignment(source_landmarks, dest_landmarks):
    # Source requires at least 4 corresponding landmarks [S1]
    if len(source_landmarks) < 4 or len(dest_landmarks) < 4:
        raise ValueError("At least 4 corresponding landmarks are required.")
    if len(source_landmarks) != len(dest_landmarks):
        raise ValueError("Source and destination landmark counts must match.")

    N = len(source_landmarks)
    # Compute centroids
    centroid_src = [sum(p[i] for p in source_landmarks) / N for i in range(3)]
    centroid_dst = [sum(p[i] for p in dest_landmarks) / N for i in range(3)]

    # Center the points
    P_src_c = [[p[i] - centroid_src[i] for i in range(3)] for p in source_landmarks]
    P_dst_c = [[p[i] - centroid_dst[i] for i in range(3)] for p in dest_landmarks]

    # Compute the covariance matrix H (3x3)
    H = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(N):
        for r in range(3):
            for c in range(3):
                H[r][c] += P_src_c[i][r] * P_dst_c[i][c]

    # Singular Value Decomposition to find rotation [G]
    U, S, Vt = svd(H)

    # Calculate rotation matrix R
    # Check for reflection
    det_Vt_U = sum(Vt[r][k] * U[c][k] for k in range(3) for r in range(3) for c in range(3))
    if det_Vt_U < 0:
        Vt[2] = [-x for x in Vt[2]]
    R = [[sum(Vt[r][k] * U[c][k] for k in range(3)) for c in range(3)] for r in range(3)]

    # Calculate translation vector t
    t = [centroid_dst[i] - sum(R[i][k] * centroid_src[k] for k in range(3)) for i in range(3)]

    # Construct homogeneous transformation matrix
    T = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    for i in range(3):
        for j in range(3):
            T[i][j] = R[i][j]
        T[i][3] = t[i]

    return T
```

## Subtopics

### Image-Based Rigid Alignment via Gradient Descent
Aligns EM image tiles acquired at different scales and spatial locations into a single coordinate system using a fixed-size reference grid [S2, unofficial]. It differs from standard n-point alignment by operating on pixel intensities rather than explicit landmarks, using gradient descent to minimize image difference energy [S2, unofficial].

*   **Definition:** Aligns EM image tiles acquired at different scales and spatial locations into a single coordinate system using a fixed-size reference grid [S2, unofficial].
*   **Steps:**
    1.  Select a lower-level image as the background (reference) image $I_L$ and a higher-level image as the target image $I_H$ [S2, unofficial].
    2.  Sub/super-sample each image based on its magnification level relative to the reference grid resolution [S2, unofficial].
    3.  Iteratively update transformation parameters (translation vector, rotation angle, zoom factor) using gradient descent along the negative gradient direction [S2, unofficial].
*   **Formula:** Minimize the image difference energy $E = \sum_{i=1}^{n} ||I_L(x_i) - (T \cdot I_H)(x_i)||^2$, where $T$ is the rigid transformation, $x_i$ is the i-th pixel index on the reference grid, and $I(x_i)$ is the pixel value of image $I$ at $x_i$ [S2, unofficial].
*   **Parameters:** Reference grid size: 256 × 256 pixels [S2, unofficial].
*   **Pitfalls:** Registration computation time is independent of the image tile size because computation is done on the fixed reference grid [S2, unofficial].
*   **Performance:** Registration running time: ~3 ms per single run on an NVIDIA Fermi GPU (GTX 580) [S2, unofficial].

## Operating characteristics
*   **Scaling:** The more landmarks specified, the better the fit, implying computational cost increases with $N$ [S1].
*   **Strengths:** Automatic registration for difficult cases; improves fit with more landmarks [S1].
*   **Limitations:** Requires manual identification of at least 4 corresponding landmarks [S1].
*   **When to use:** When manual transformation is difficult and corresponding landmarks can be identified [S1].

## Background
The method is provided as an automatic registration tool within the VIVIAN system for multimodal volume-based tumor neurosurgery planning [S1]. It is used to align volumetric objects, such as tumors and vessels, for intersection analysis [S1].

## Sources
[S1] Multimodal volume-based tumor neurosurgery planning in the virtual workbench, https://doi.org/10.1007/bfb0056289, fetched 2026-10-26
[S2] Petascale Volume Visualization of Microscopy Data Streams, https://vcg.seas.harvard.edu/publications/20130101-exploring-the-connectome-petascale-volume-visualization-of-microscopy-data-streams/paper, fetched 2026-10-27 (unofficial)
