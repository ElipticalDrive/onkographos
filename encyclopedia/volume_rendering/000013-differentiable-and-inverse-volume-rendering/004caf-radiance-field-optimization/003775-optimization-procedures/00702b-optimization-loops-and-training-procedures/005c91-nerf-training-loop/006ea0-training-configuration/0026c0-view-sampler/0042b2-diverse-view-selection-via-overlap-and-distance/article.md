# Diverse View Selection via Overlap and Distance

Also called: Alg.1, Camera View Selection Algorithm, Iterative Diverse View Sampling

## Overview
This method iteratively selects a diverse subset of $N_v$ camera views from a 3D scene by enforcing minimum thresholds for spatial overlap and geometric distance between newly sampled views and previously selected ones [S1]. It explicitly uses frustum intersection and extrinsic pose metrics to guarantee coverage diversity [S1].

## How it works
**Inputs:**
- Set of candidate camera views (extrinsics $E_i = [R_i, t_i]$) [S1].
- Target number of views $N_v$ [S1].
- Overlap threshold $T_o$ [S1].
- Distance threshold $T_d$ [S1].

**Outputs:**
- List of selected camera views $V$ [S1].

**Data Structures:**
- $V_{sel}$: A list of selected camera extrinsics, initialized as empty [S1].
- $n$: Integer counter of selected views, initialized to 0 [S1].

**Formulas:**
1. **Frustum Overlap ($O$):** The Intersection over Union (IoU) of the viewing frustums $A$ and $B$ of two cameras $E_1$ and $E_2$ [S1]:
   $$ O(E_1, E_2) = \frac{|A \cap B|}{|A \cup B|} $$
2. **Geometric Distance ($D$):** The sum of Euclidean distance between camera centers and angular difference between orientations [S1]:
   $$ D(E_1, E_2) = \|t_1 - t_2\|_2 + \arccos\left(\frac{\text{Tr}(R_2^T R_1) - 1}{2}\right) $$
   where $t$ is the translation vector and $R$ is the rotation matrix [S1].
3. **Aggregate Overlap:** For a new view $E_{new}$ against the selected set $V_{sel}$, the maximum overlap with any existing view [S1]:
   $$ \text{Overlap}(E_{new}, V_{sel}) = \max_{E_i \in V_{sel}} O(E_{new}, E_i) $$
4. **Aggregate Distance:** For a new view $E_{new}$ against the selected set $V_{sel}$, the minimum distance to any existing view [S1]:
   $$ \text{Distance}(E_{new}, V_{sel}) = \min_{E_i \in V_{sel}} D(E_{new}, E_i) $$

**Parameters:**
- $N_v = 200$ [S1].
- $T_o = 0.3$ [S1].
- $T_d = 0.2$ [S1].

**Steps:**
1. Initialize $V_{sel} \leftarrow \{\}$, $n \leftarrow 0$, $N_v \leftarrow 200$, $T_o \leftarrow 0.3$, $T_d \leftarrow 0.2$ [S1].
2. Repeat the following loop:
   a. Sample a candidate camera view $E_{new}$ from the available pool [S1].
   b. If $n = 0$: append $E_{new}$ to $V_{sel}$, increment $n \leftarrow n + 1$ [S1].
   c. Else ($n > 0$): calculate $\text{overlap} = \text{Overlap}(E_{new}, V_{sel})$ and $\text{distance} = \text{Distance}(E_{new}, V_{sel})$ [S1]. If $\text{overlap} \ge T_o$ and $\text{distance} \ge T_d$: append $E_{new}$ to $V_{sel}$, increment $n \leftarrow n + 1$ [S1].
   d. Continue until $n \ge N_v$ [S1].
3. Output $V = V_{sel}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def select_views(candidates, Nv=200, To=0.3, Td=0.2):
    selected = []
    n = 0
    while n < Nv:
        # Sample a candidate view from the pool [S1]
        candidate = random.choice(candidates)
        
        if n == 0:
            selected.append(candidate)
            n += 1
        else:
            # Calculate max overlap with any existing selected view
            max_overlap = 0.0
            for existing in selected:
                o = compute_overlap(candidate, existing)
                if o > max_overlap:
                    max_overlap = o
            
            # Calculate min distance to any existing selected view
            min_dist = float('inf')
            for existing in selected:
                d = compute_distance(candidate, existing)
                if d < min_dist:
                    min_dist = d
            
            if max_overlap >= To and min_dist >= Td:
                selected.append(candidate)
                n += 1
    return selected

def compute_overlap(E1, E2):
    # Sources do not specify the exact algorithm for 3D frustum intersection/union volume [G]
    return 0.0

def compute_distance(E1, E2):
    t1, t2 = E1.t, E2.t
    R1, R2 = E1.R, E2.R
    
    # Euclidean distance ||t1 - t2||_2
    pos_dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(t1, t2)))
    
    # Angular distance arccos((Tr(R2^T R1) - 1) / 2)
    # Compute trace of R2^T @ R1 manually
    trace_val = sum(R2[i][j] * R1[i][j] for i in range(3) for j in range(3))
    # Clamp to [-1, 1] for numerical stability [G]
    trace_val = max(-1.0, min(1.0, trace_val))
    angle_dist = math.acos((trace_val - 1) / 2)
    
    return pos_dist + angle_dist
```

**Edge Cases and Pitfalls:**
- **Frustum Intersection:** Calculating $|A \cap B|$ and $|A \cup B|$ requires 3D geometry operations [S1]. If frustums do not intersect, the overlap is 0 [S1].
- **Rotation Singularity:** The term $\arccos((\text{Tr}(R_2^T R_1) - 1)/2)$ computes the angle between rotations [G]. The argument to $\arccos$ must be clamped to $[-1, 1]$ to avoid NaNs due to floating-point errors [G].
- **Termination:** If the candidate pool is smaller than $N_v$ or no remaining candidates satisfy the thresholds, the loop may not terminate or may return fewer than $N_v$ views [G]. The source does not specify a fallback [S1].

## Subtopics

### Evaluation View Selection Protocol
A standardized procedure for sampling reference and target views to evaluate interpolation and extrapolation in novel view synthesis [S2, unofficial]. For CO3D, it samples 20 reference view pairs per scene within a frame distance of 16 to 25, respecting circular camera motion, and random target views within (interpolation) or outside (extrapolation) the reference views [S2, unofficial]. For RealEstate10k, it samples one reference view pair per scene within a frame distance of 45 to 135, requiring mutual overlap (epipolar line coverage) of at least 60%, and extrapolation target views up to 45 frames before the first or after the second reference view [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The algorithm is iterative [G]. Each iteration involves computing overlap and distance against all currently selected views ($O(n)$ per candidate) [G]. The total complexity depends on the density of the candidate pool and the acceptance rate [G]. In the worst case, if few views are accepted, many candidates are sampled and discarded [G].
- **Memory Complexity:** $O(N_v)$ to store the selected views [G].
- **Strengths:** Explicitly controls diversity via geometric metrics, ensuring broad coverage of the scene [S1].
- **Limitations:** Computationally expensive if the candidate pool is large and thresholds are strict, leading to many rejected samples [G]. Requires 3D frustum intersection calculations for overlap [S1].
- **When to use:** When training generalizable NeRF models that require diverse input views [S1].
- **When not to use:** When computational resources are limited and approximate diversity metrics suffice, or when the scene has very few available cameras [G].

## Background
The method was introduced in "ContraNeRF: Generalizable Neural Radiance Fields for Synthetic-to-real Novel View Synthesis via Contrastive Learning" [S1]. It is used to select input views for training generalizable neural radiance fields, ensuring that the model sees a diverse set of perspectives to improve synthesis quality on unseen scenes [S1]. The specific parameters ($N_v=200, T_o=0.3, T_d=0.2$) were used in experiments on the ScanNet dataset [S1].

## Sources
[S1] ContraNeRF: Generalizable Neural Radiance Fields for Synthetic-to-real Novel View Synthesis via Contrastive Learning, https://doi.org/10.1109/cvpr52729.2023.01584, fetched 2026-10-29
[S2] latentSplat, https://arxiv.org/abs/2403.16292, fetched 2026-10-27 (unofficial)
