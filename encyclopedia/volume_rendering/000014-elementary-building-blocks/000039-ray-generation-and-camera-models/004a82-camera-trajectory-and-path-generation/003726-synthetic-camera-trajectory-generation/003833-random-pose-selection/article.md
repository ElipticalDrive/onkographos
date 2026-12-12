# Random Pose Selection


## Overview
Random Pose Selection generates a novel camera pose by interpolating between two randomly selected training poses, ensuring the resulting view remains within the observed region of the scene [S1]. It addresses the problem of rendering failures on unobserved parts by avoiding poses that are too distant from the training data, distinguishing it from [Random Camera Sampling](15470-random-camera-sampling.md) which may sample arbitrarily without such proximity constraints [S1].

## How it works
**Inputs:**
- $P = \{ \{R_i, t_i\} \}_{i=1}^N$: A set of $N$ training poses, where each pose consists of a rotation matrix $R_i \in \mathbb{R}^{3 \times 3}$ and a translation vector $t_i \in \mathbb{R}^3$ [S1].
- $\theta$: Rotation distance threshold [S1].
- $d$: Translation distance threshold [S1].

**Outputs:**
- $p_{out} \in \mathbb{R}^{4 \times 4}$: The output camera pose matrix [S1].
- Intrinsic matrix and image shape: Randomly selected from the training set corresponding to the selected poses [S1].

**Data Structures:**
- Pose representation: A 4x4 homogeneous transformation matrix [S1]. The upper-left 3x3 block stores the rotation $R$, the upper-right 3x1 column stores the translation $t$, and the bottom-right element is 1 [S1].

**Parameters:**
- $\theta = 24\pi$: Rotation distance threshold [S1].
- $d = 0.5$: Translation distance threshold [S1].
- $s \sim \mathcal{U}[0, 1]$: Interpolation factor, uniformly sampled [S1].

**Formulas:**
1.  **Rotation Distance:**
    $$D_R(R_1, R_2) = \arccos\left(\frac{\text{Tr}(R_2^{-1} R_1)}{2} - 1\right)$$
    where $\text{Tr}(\cdot)$ is the trace of a matrix [S1].

2.  **Translation Distance:**
    $$D_t(t_1, t_2) = \|t_2 - t_1\|_2^2$$
    where $\|\cdot\|_2$ is the Euclidean norm [S1].

3.  **Axis-Angle Conversion:**
    -   $\text{R2AA}(R)$: Converts rotation matrix $R$ to axis-angle representation $(v, \theta)$, where $v$ is the axis and $\theta$ is the angle [S1].
    -   $\text{AA2R}(v, \theta)$: Converts axis-angle $(v, \theta)$ to rotation matrix $R$ [S1].

4.  **Reduced Angle Rotation:**
    $$\text{ReduceAngle}(R, s) = \text{AA2R}\left(v, s \cdot \theta\right)$$
    where $(v, \theta) = \text{R2AA}(R)$ [S1]. This scales the rotation angle by $s$ while keeping the axis $v$ constant [S1].

5.  **Intermediate Rotation:**
    $$R_{jk} = \text{ReduceAngle}(R_2 R_1^{-1}, s) R_1$$
    This computes the relative rotation from $R_1$ to $R_2$, scales it by $s$, and applies it to $R_1$ [S1].

**Steps:**
1.  Initialize output pose $p_{out}$ as a 4x4 matrix [S1].
2.  Randomly select two indices $j$ and $k$ from $\{1, \dots, N\}$ [S1].
3.  While $D_R(R_j, R_k) \ge \theta$ AND $D_t(t_j, t_k) \ge d$:
    a. Re-randomly select $j$ and $k$ [S1].
4.  Compute the intermediate rotation $R_{jk}$ using the formula for $\text{IntermediateRot}(R_j, R_k, s)$ [S1].
5.  Set the upper-left 3x3 block of $p_{out}$ to $R_{jk}$ [S1].
6.  Set the translation column of $p_{out}$ (indices $[:3, 3]$) to $s t_k + (1 - s) t_j$ [S1].
7.  Set the bottom-right element of $p_{out}$ (index $[3, 3]$) to 1 [S1].
8.  Randomly select an intrinsic matrix and image shape from the training set for the output pose [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def random_pose_selection(P, theta, d):
    """
    Selects an intermediate camera pose between two randomly chosen training poses.
    
    Args:
        P: List of tuples (R, t), where R is 3x3 rotation matrix, t is 3x1 translation vector.
        theta: Rotation distance threshold.
        d: Translation distance threshold.
        
    Returns:
        pout: 4x4 camera pose matrix.
    """
    N = len(P)
    
    def rotation_distance(R1, R2):
        # DR(R1, R2) = arccos(Tr(R2^-1 R1)/2 - 1)
        rel_rot = R2.T @ R1
        trace_val = np.trace(rel_rot)
        cos_angle = trace_val / 2.0 - 1.0
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.arccos(cos_angle)

    def translation_distance_sq(t1, t2):
        # Dt(t1, t2) = ||t2 - t1||_2^2
        return np.sum((t2 - t1) ** 2)

    def r2aa(R):
        """Convert rotation matrix to axis-angle (v, theta)."""
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
        if np.isclose(angle, 0):
            return np.array([1.0, 0.0, 0.0]), 0.0
        v = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1]
        ])
        v = v / (2 * np.sin(angle))
        return v, angle

    def aa2r(v, theta):
        """Convert axis-angle to rotation matrix."""
        if np.isclose(theta, 0):
            return np.eye(3)
        vx, vy, vz = v
        K = np.array([
            [0, -vz, vy],
            [vz, 0, -vx],
            [-vy, vx, 0]
        ])
        # Rodrigues' rotation formula: R = I + sin(theta)K + (1-cos(theta))K^2
        R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
        return R

    def reduce_angle(R, s):
        """Scale the rotation angle of R by s."""
        v, theta = r2aa(R)
        return aa2r(v, s * theta)

    def intermediate_rot(R1, R2, s):
        """Compute intermediate rotation."""
        # IntermediateRot(R1, R2, s) = ReduceAngle(R2 R1^-1, s) R1
        rel_rot = R2 @ R1.T
        reduced = reduce_angle(rel_rot, s)
        return reduced @ R1

    # Step 2: Randomly select two indices
    j = np.random.randint(0, N)
    k = np.random.randint(0, N)
    
    Rj, tj = P[j]
    Rk, tk = P[k]
    
    # Step 3: Check distances
    while rotation_distance(Rj, Rk) >= theta and translation_distance_sq(tj, tk) >= d:
        j = np.random.randint(0, N)
        k = np.random.randint(0, N)
        Rj, tj = P[j]
        Rk, tk = P[k]
        
    # Sample interpolation factor s once
    s = np.random.uniform(0, 1)
    
    # Step 4: Compute intermediate rotation
    Rjk = intermediate_rot(Rj, Rk, s)
    
    # Step 5-7: Construct output pose
    pout = np.eye(4)
    pout[:3, :3] = Rjk
    pout[:3, 3] = s * tk + (1 - s) * tj
    pout[3, 3] = 1
    
    return pout
```

**Edge Cases and Pitfalls:**
-   **No Valid Pair:** If no pair of training poses satisfies the distance thresholds, the loop may run indefinitely [G]. In practice, if the training set is sparse, this might require relaxing thresholds or falling back to a single random pose [G].
-   **Rotation Ambiguity:** The rotation distance formula relies on the trace [G]. For rotations close to 180 degrees, numerical precision in `arccos` can be sensitive [G].
-   **Intrinsic Selection:** The method requires randomly selecting an intrinsic matrix from the training set, implying that the output pose is coupled with a specific camera calibration from the dataset [S1].

## Subtopics

### [Random Pose Perturbation](11415-random-pose-perturbation.md)
Random Pose Perturbation generates random camera poses within the SE(3) group biased around a reference pose to ensure feature visibility and uniform coverage of the local pose space. It differs from the base method by focusing on local exploration around a specific view rather than interpolating between two distant training views.

### [Nearest Camera Pose Selection](12726-nearest-camera-pose-selection.md)
Nearest Camera Pose Selection identifies the most relevant training images for a novel view by finding camera poses with minimal positional and angular distance. It addresses the problem of selecting appropriate context for feature reprojection or rendering enhancement by ensuring the selected neighbors share significant image content overlap with the target view. It differs from [Pose Grouping and Representative View Selection](13042-pose-grouping-and-representative-view-selection.md) by selecting the closest subset based on minimal distance rather than partitioning the dataset into clusters to ensure geometric coverage.

### Pose Weighted Sampling
Pose Weighted Sampling is a sampling strategy for candidate camera poses that reduces the likelihood of sampling invalid locations while retaining stochasticity [S2]. It uses an empirical pose distribution weighted by scene occupancy [S2]. The steps are:
1.  Query the generator at each candidate pose location to retrieve the corresponding occupancy ($\sigma$ value predicted by the model) [S2].
2.  Normalize the retrieved occupancy values using a softmin function to produce sampling weights for a multinomial distribution [S2].
3.  Sample candidate poses from the resulting multinomial distribution [S2].

## Operating characteristics
-   **Time Complexity:** The selection process involves random sampling and distance calculations [G]. In the worst case, if the training set is sparse and thresholds are strict, the loop may iterate many times, but typically it converges quickly [G]. Distance calculation is $O(1)$ for fixed-size matrices [G].
-   **Memory Complexity:** $O(N)$ to store the training poses [G].
-   **Strengths:** Ensures rendered views are within the observed region, avoiding artifacts on unobserved parts [S1]. Simple to implement [G].
-   **Limitations:** Relies on the density and coverage of the training set [G]. If training poses are sparse, the generated poses may still be limited in diversity [G]. Does not account for scene geometry (e.g., occlusions) directly, unlike [Pose Weighted Sampling](11415-random-pose-perturbation.md) which uses occupancy [S2].
-   **When to use:** When training data is dense and covers the scene well, and the goal is to generate novel views within the observed domain [G].
-   **When not to use:** When the scene has large unobserved regions or when invalid locations (e.g., inside walls) are a concern, in which case [Pose Weighted Sampling](11415-random-pose-perturbation.md) is preferred [S2].

## Background
Random Pose Selection was proposed in the context of PeRFception, a method for perception using radiance fields [S1]. It was introduced to address the failure of neural radiance fields to reliably render frames when attempting to render extremely unobserved parts, which are significantly out of train-view coverage [S1]. The method is part of the training pipeline to ensure that the model learns to render coherent images from poses that are plausible given the training data [S1].

## Sources
[S1] PeRFception: Perception using Radiance Fields, https://doi.org/10.48550/arxiv.2208.11537, fetched 2026-10-26
[S2] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
