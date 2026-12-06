# BasicViewpointEvaluator

Also called: Next Best View (NBV) Evaluator

## Overview
BasicViewpointEvaluator is a reference-free metric evaluator that scores candidate viewpoints for volume reconstruction by counting occupied and unknown voxels visible from each pose [S1, unofficial]. It differs from sibling methods by using a simple linear combination of voxel counts rather than entropy-based information gain, making it computationally lightweight [S1, unofficial]. It serves as the core scoring engine for [Adaptive Best View Selection](17096-adaptive-best-view-selection.md) [S1, unofficial].

## How it works
**Inputs:**
- Point cloud with intensity (`PointCloudXYZI`): $N$ points, where intensity $I < 0$ indicates empty space, $I > 0$ indicates occupied space, and $I \approx 0$ indicates unknown space [S1, unofficial].
- Candidate viewpoints: A set of $M$ poses generated via spherical coordinate sampling [S1, unofficial].
- Voxel filter: An optional interface to restrict evaluation to specific regions (e.g., bounding box or sphere) [S1, unofficial].
- Parameters:
  - $w_u$: Unknown weight parameter [S1, unofficial].
  - $w_o$: Occupied weight parameter [S1, unofficial].
  - $m\_voxel\_resolution$: Voxel grid resolution [S1, unofficial].
  - $m\_sensor\_range\_max$: Maximum sensor range [S1, unofficial].
  - $m\_sphere\_radius$: Radius for viewpoint generation [S1, unofficial].
  - $m\_vertical\_res, m\_horizontal\_res$: Image resolution [S1, unofficial].
  - $m\_hhfov, m\_hvfov$: Half-field of view in radians [S1, unofficial].
  - Sampling ranges: `MinMaxStep` objects for latitude, longitude, and Z-rotation [S1, unofficial].

**Outputs:**
- A list of candidate viewpoints, each associated with a score $W$ and voxel statistics (occupied count $O$, unknown count $U$) [S1, unofficial].

**Data Structures:**
1. **Candidate Viewpoint Record**:
   - `viewpoint`: 4×4 transformation matrix (`Eigen::Affine3f`) [S1, unofficial].
   - `occupied`: `int` (count of occupied voxels) [S1, unofficial].
   - `unknown`: `int` (count of unknown voxels) [S1, unofficial].
   - Memory alignment: `EIGEN_MAKE_ALIGNED_OPERATOR_NEW` [S1, unofficial].
2. **Sampling Range**:
   - `min`: `double` [S1, unofficial].
   - `max`: `double` [S1, unofficial].
   - `step`: `double` [S1, unofficial].
3. **Voxel Filter Interface**:
   - Method: `Evaluate(cloud, pidx, viewpoint)` returns `bool` [S1, unofficial].
   - Implementations: `TBBoxVoxelFilter` (checks bounds), `TSphereVoxelFilter` (checks distance from center) [S1, unofficial].

**Algorithm:**
1. **Initialization**: Reset state flags (`m_sensor_poses_computed`, `m_pose_weights_computed`, `m_ordered_pose_indices_computed`) to `false` if inputs (cloud, POI, poses, filter) change [S1, unofficial].
2. **Candidate Generation**: Generate $M$ candidate viewpoints using spherical coordinate sampling within the specified `MinMaxStep` ranges for latitude, longitude, and Z-rotation, centered at the sphere radius [S1, unofficial].
3. **Evaluation Loop**: For each candidate viewpoint $V_i$:
   a. Initialize counters $O_i = 0$, $U_i = 0$ [G].
   b. For each point $v$ in the point cloud:
      i. If a voxel filter is active, call `Evaluate(cloud, v.index, V_i)` [S1, unofficial]. If `false`, skip.
      ii. Determine voxel state based on intensity $I_v$:
          - If $I_v > 0$, increment $O_i$ [S1, unofficial].
          - If $I_v \approx 0$, increment $U_i$ [S1, unofficial].
          - If $I_v < 0$, ignore (empty space) [S1, unofficial].
   c. Compute score $W_i = w_u \cdot U_i + w_o \cdot O_i$ [S1, unofficial].
   d. Store $(V_i, O_i, U_i, W_i)$ in the candidate list [S1, unofficial].
4. **Termination**: If a `TerminationCondition` adapter is provided and `isTerminated()` returns `true`, exit early [S1, unofficial].
5. **Output**: Return the list of candidates with their scores [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class MinMaxStep:
    def __init__(self, min_val, max_val, step_val):
        self.min = min_val
        self.max = max_val
        self.step = step_val

class Pose:
    def __init__(self, x, y, z, z_rot):
        self.x = x
        self.y = y
        self.z = z
        self.z_rot = z_rot

class VoxelFilter:
    def evaluate(self, cloud, pidx, viewpoint):
        raise NotImplementedError

class TerminationCondition:
    def is_terminated(self):
        raise NotImplementedError

def step_range(start, stop, step):
    """Yields floats from start to stop with given step."""
    val = start
    while val < stop:
        yield val
        val += step

class BasicViewpointEvaluator:
    def __init__(self, w_u, w_o, sphere_radius, lat_range, lon_range, z_range):
        self.w_u = w_u
        self.w_o = w_o
        self.sphere_radius = sphere_radius
        self.lat_range = lat_range
        self.lon_range = lon_range
        self.z_range = z_range
        self.voxel_filter = None
        self.candidates = []
        self.flags = {
            'poses_computed': False,
            'weights_computed': False,
            'ordered_computed': False
        }

    def set_voxel_filter(self, filter_obj):
        self.voxel_filter = filter_obj

    def generate_candidates(self):
        candidates = []
        for lat in step_range(self.lat_range.min, self.lat_range.max, self.lat_range.step):
            for lon in step_range(self.lon_range.min, self.lon_range.max, self.lon_range.step):
                for z_rot in step_range(self.z_range.min, self.z_range.max, self.z_range.step):
                    x = self.sphere_radius * math.sin(lat) * math.cos(lon)
                    y = self.sphere_radius * math.sin(lat) * math.sin(lon)
                    z = self.sphere_radius * math.cos(lat)
                    candidates.append(Pose(x, y, z, z_rot))
        return candidates

    def evaluate_candidate(self, cloud, pose):
        occupied = 0
        unknown = 0
        for i, point in enumerate(cloud):
            if self.voxel_filter and not self.voxel_filter.evaluate(cloud, i, pose):
                continue
            intensity = point.intensity
            if intensity > 0:
                occupied += 1
            elif abs(intensity) < 1e-6:
                unknown += 1
        score = self.w_u * unknown + self.w_o * occupied
        return {
            'viewpoint': pose,
            'occupied': occupied,
            'unknown': unknown,
            'score': score
        }

    def compute_scores(self, cloud, termination_condition=None):
        if self.flags['poses_computed']:
            return self.candidates
        candidates = self.generate_candidates()
        self.candidates = []
        for pose in candidates:
            if termination_condition and termination_condition.is_terminated():
                break
            result = self.evaluate_candidate(cloud, pose)
            self.candidates.append(result)
        self.flags['poses_computed'] = True
        self.flags['weights_computed'] = True
        return self.candidates
```

**Edge Cases and Pitfalls:**
- **Intensity Precision**: The exact threshold for "unknown" ($I \approx 0$) is not given in the sources [S1, unofficial]. Implementers must choose a small epsilon (e.g., $10^{-6}$) [G].
- **Filtering**: If no voxel filter is set, all voxels are evaluated, which may be computationally expensive for large clouds [S1, unofficial].
- **Termination**: The `TerminationCondition` adapter is optional [S1, unofficial]. If not provided, the loop runs for all candidates [S1, unofficial].

## Subtopics

### [Adaptive Best View Search](17455-adaptive-best-view-search.md)
Uses iterative refinement to find the best view rather than evaluating a fixed candidate set. Choose it when the search space is too large for exhaustive evaluation.

### [Viewpoint Entropy for Volumes](19451-viewpoint-entropy-for-volumes.md)
Uses entropy metrics for scoring, providing more nuanced information gain estimates than simple voxel counts. Choose it when geometric uncertainty modeling is required.

### [SA-Points (Self-Augmented Pre-filtering)](20845-sa-points-self-augmented-pre-filtering.md)
Pre-filters points to improve evaluation speed before scoring. Choose it when point cloud density is high and evaluation latency is critical.

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Performance**: Not given in the sources [S1, unofficial].
- **Strengths**: Not given in the sources [S1, unofficial].
- **Limitations**: Not given in the sources [S1, unofficial].
- **When to Use**: Not given in the sources [S1, unofficial].
- **When Not to Use**: Not given in the sources [S1, unofficial].

## Background
The BasicViewpointEvaluator was developed as part of the `basic_next_best_view` ROS package by R. Monica [S1, unofficial]. It is designed for robotic exploration tasks where rapid viewpoint selection is critical [S1, unofficial].

## Sources
[S1] RMonica/basic_next_best_view, https://github.com/RMonica/basic_next_best_view, fetched 2026-10-24 (unofficial)
