# Progressive Camera Placement for NeRF

Also called: Greedy Optimization for Camera Placement, Next Best View Estimation via Observation Frequency and Angular Uniformity

## Overview
This method is a greedy optimization algorithm that selects camera positions to maximize a reconstruction quality metric $E(C, B_{32})$, which combines observation frequency and angular uniformity, to improve NeRF reconstruction quality with fewer images [S1, unofficial]. Unlike uncertainty-based methods (e.g., ActiveNeRF), this method does not require additional image acquisition to estimate reconstruction quality, making it cheaper to compute [S1, unofficial]. It builds on [NeRF Training Loop](970-nerf-training-loop.md) by dynamically selecting the next best view based on the current state of the occupancy grid and camera set [S1, unofficial].

## How it works
**Inputs:**
- $T$: Total number of cameras to sample (Typical value: 100) [S1, unofficial].
- $N$: Number of candidate cameras sampled in each iteration (Typical value: 1000) [S1, unofficial].
- $B$: The spatial bounds used to discretize the sampling space [S1, unofficial].
- $B_f$: An initial empty bounding box defined by the user to safely sample the first 20 cameras when no occupancy grid exists [S1, unofficial].
- $\gamma$: Non-linear scaling factor that modulates the importance of observing points that are less frequently observed compared to those already observed frequently [S1, unofficial].
- Occupancy Grid: Provided by the NeRF implementation (e.g., Instant-NGP) or computed on-the-fly by sampling 3-D space, storing density, and binarizing with a threshold [S1, unofficial].

**Outputs:**
- Camera set $C$: The sequence of selected camera poses [S1, unofficial].
- Acquired images: Rendered or captured images at each selected pose [S1, unofficial].

**Data Structures:**
- $B_{32}$: A regular grid inside the bounding box $B$ with resolution $32 \times 32 \times 32$, used to discretize the space for evaluating reconstruction quality [S1, unofficial].
- Nodes: The set of points in $B_{32}$ [S1, unofficial].

**Algorithm Steps:**
1. Initialize total camera count $T=100$, candidate count $N=1000$, nodes as $B_{32}$, and camera set $C$ as empty [S1, unofficial].
2. While the number of cameras in $C$ is less than or equal to $T$:
    a. Determine the bounding box `aabb` for sampling: use $B$ if $|C| > 20$, otherwise use $B_f$ [S1, unofficial].
    b. Sample $N$ random candidate cameras $C_p$ inside the bounding box `aabb` [S1, unofficial].
    c. For each candidate camera $c$ in $C_p$, compute the reconstruction quality score $E_c = E(C \cup c, \text{nodes})$ using Eq. (3) [S1, unofficial].
    d. Select the candidate camera $c_{max}$ that maximizes the score $E_c$ [S1, unofficial].
    e. Acquire an image from $c_{max}$ and insert it into the camera set $C$ [S1, unofficial].
    f. If the number of cameras in $C$ is greater than 20, train the NeRF model for 250 iterations [S1, unofficial].

**Formulas:**
The reconstruction quality metric $E(C, B_{32})$ is defined as [S1, unofficial]:
$$
E(C, B_{32}) = \sum_{p \in B_{32}} \left( (1 - TV(f_{pC}, u)) + O_f(p)^\gamma \right)
$$
where:
- $f_{pC}$ is the empirical PDF in the angular domain for point $p$ and camera set $C$ [S1, unofficial].
- $u$ is the uniform PDF in the same domain [S1, unofficial].
- $\gamma$ is the non-linear scaling factor [S1, unofficial].

The observation frequency $O_f(p)$ is defined as [S1, unofficial]:
$$
O_f(p) = \frac{\sum_{C_i \in C} \mathbb{1}_{obs}(C_i, p)}{|C|}
$$
where $\mathbb{1}_{obs}$ is an indicator function that is 1 if point $p$ lies inside the frustum of camera $C_i$, and $|C|$ is the total number of cameras in the current set [S1, unofficial].

The total variation distance $TV(f_p, u)$ is defined as [S1, unofficial]:
$$
TV(f_p, u) = \frac{1}{2} \sum_{\theta, \phi \in \Omega} |f_p(\theta, \phi) - u(\theta, \phi)|
$$
where $f_p$ is the empirical PDF of camera directions observing point $p$, $u$ is the uniform PDF, and $\Omega$ is the angular domain [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def progressive_camera_placement(T=100, N=1000, gamma=1.0, B=None, Bf=None, num_bins=32):
    # Initialize parameters
    nodes = generate_grid_32x32x32()  # Regular grid inside bounding box B
    C = []                           # Camera set
    occupancy_grid = get_occupancy_grid() # From Instant-NGP or computed on-the-fly [S1, unofficial]
    
    while len(C) <= T:
        # Determine bounding box for sampling
        if len(C) > 20:
            aabb = B
        else:
            aabb = Bf  # User-defined empty bounding box
            
        # Sample candidate cameras
        Cp = sample_random_cameras(N, aabb)
        
        # Filter candidates based on occupancy
        valid_candidates = []
        for c in Cp:
            if is_in_free_space(c.center, occupancy_grid) and \
               is_not_too_close_to_occupied(c, occupancy_grid):
                valid_candidates.append(c)
                
        # Compute scores for valid candidates
        best_score = float('-inf')
        c_max = None
        
        for c in valid_candidates:
            score = 0.0
            for p in nodes:
                # Compute observation frequency for C U {c}
                obs_count = 0
                for cam in C:
                    if is_inside_frustum(cam, p):
                        obs_count += 1
                if is_inside_frustum(c, p):
                    obs_count += 1
                num_cameras = len(C) + 1
                Of_p = obs_count / num_cameras
                
                # Compute angular uniformity (TV distance)
                directions = []
                for cam in C:
                    if is_inside_frustum(cam, p):
                        directions.append(get_direction(cam, p))
                if is_inside_frustum(c, p):
                    directions.append(get_direction(c, p))
                    
                fp = compute_empirical_pdf(directions, num_bins)
                u = 1.0 / num_bins
                TV_fp_u = total_variation_distance(fp, u, num_bins)
                
                score += (1 - TV_fp_u) + (Of_p ** gamma)
            
            if score > best_score:
                best_score = score
                c_max = c
                
        # Acquire image and add to set
        image = acquire_image(c_max)
        C.append(c_max)
        
        # Train NeRF if enough cameras [S1, unofficial]
        if len(C) > 20:
            # train_nerf(iterations=250)
            pass
            
    return C

# Helper functions (standard operations)
def generate_grid_32x32x32():
    return [(x, y, z) for x in range(32) for y in range(32) for z in range(32)]

def get_occupancy_grid():
    # Returns occupancy grid from Instant-NGP or computes by sampling 3D space and binarizing density [S1, unofficial]
    pass

def sample_random_cameras(count, aabb):
    # Returns list of camera poses with random positions inside aabb and random orientations [S1, unofficial]
    pass

def is_in_free_space(point, grid):
    # Returns True if point is not marked as occupied in the occupancy grid [S1, unofficial]
    pass

def is_not_too_close_to_occupied(cam, grid):
    # Returns True if camera does not observe occupied space from too close [S1, unofficial]
    pass

def is_inside_frustum(cam, point):
    # Returns True if point projects inside camera frustum [G]
    pass

def get_direction(cam, point):
    # Returns normalized vector from camera center to point in spherical coordinates [G]
    pass

def compute_empirical_pdf(directions, num_bins):
    # Constructs histogram of directions weighted by spherical surface area [S1, unofficial]
    hist = [0.0] * num_bins
    for d in directions:
        theta, phi = spherical_from_vector(d)
        bin_idx = int(theta / math.pi * num_bins) % num_bins
        weight = math.sin(theta)  # Surface area element for spherical coordinates
        hist[bin_idx] += weight
    total = sum(hist)
    if total == 0:
        return [0.0] * num_bins
    return [h / total for h in hist]

def total_variation_distance(fp, u, num_bins):
    # Returns 0.5 * sum(|fp - u|) over angular domain bins [S1, unofficial]
    return 0.5 * sum(abs(fp[i] - u) for i in range(num_bins))

def spherical_from_vector(v):
    # Standard conversion from Cartesian to spherical coordinates [G]
    theta = math.acos(v.z / math.sqrt(v.x**2 + v.y**2 + v.z**2))
    phi = math.atan2(v.y, v.x)
    return theta, phi

def acquire_image(cam):
    # Renders or captures image at camera pose using Cycles/Blender API [S1, unofficial]
    pass
```

**Edge Cases and Pitfalls:**
- **Chicken-and-egg problem:** An occupancy grid is needed to place cameras in free space, but it requires an initial reconstruction [S1, unofficial]. Solution: User defines an empty bounding box $B_f$ for the first 20 cameras [S1, unofficial].
- **Camera placement must avoid occupied space:** Filter out candidate cameras whose center lies in occupied space or observes occupied space from too close, using an occupancy grid or on-the-fly density sampling [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The algorithm requires computing the score for $N$ candidates in each iteration [S1, unofficial]. Each score computation involves iterating over all nodes in $B_{32}$ ($32^3 = 32768$ nodes) and checking frustum intersection and angular distribution [S1, unofficial]. This makes each iteration relatively expensive, requiring a few seconds to propose a new camera in an unoptimized implementation [S1, unofficial].
- **Memory Complexity:** Depends on the occupancy grid and the NeRF model [S1, unofficial]. The grid $B_{32}$ is small ($32^3$ nodes) [S1, unofficial]. The main memory usage comes from the NeRF model and the occupancy grid provided by Instant-NGP [S1, unofficial].
- **Measured Performance:** The method was evaluated on synthetic scenes using Instant-NGP and Blender’s Cycles renderer [S1, unofficial]. It allows high-quality capture with a small number of photos, reducing capture time and optimizing resulting image quality [S1, unofficial].
- **Strengths:** Cheap to compute compared to uncertainty-based methods; easily interpretable by a user; allows modification of regions with more importance [S1, unofficial].
- **Limitations:** Requires an initial bounding box $B_f$ for the first 20 cameras; unoptimized implementation is slow (seconds per camera); relies on the quality of the occupancy grid [S1, unofficial].
- **When to use:** When capturing with a robotic or drone-based system where latency of moving the capture agent is high, and a few training iterations between captures are acceptable [S1, unofficial].
- **When not to use:** When the scene geometry is completely unknown and no bounding box can be defined, or when the occupancy grid is unavailable and cannot be approximated [S1, unofficial].

## Background
The method was introduced by Georgios Kopanas and George Drettakis in the paper "Improving NeRF Quality by Progressive Camera Placement for Free-Viewpoint Navigation" [S1, unofficial]. It was implemented by interfacing Instant-NGP with Blender’s Python API and Cycles renderer for synthetic scenes [S1, unofficial]. The source code and data were made available at https://gitlab.inria.fr/fungraph/progressive-camera-placement [S1, unofficial].

## Sources
[S1] Improving NeRF quality by progressive camera placement, https://arxiv.org/abs/2309.00014, fetched 2026-10-26 (unofficial)
