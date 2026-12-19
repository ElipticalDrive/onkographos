# Bayesian occupancy posterior update

Also called: Log-odds occupancy integration

## Overview
This method incrementally updates the Bayesian occupancy posterior of a volumetric map when a new beam endpoint measurement arrives, replacing the per-voxel update rule of standard TSDF integrators while sharing the grow-then-inject scaffold [S2, unofficial]. It sets itself apart from sibling methods by explicitly modeling occupancy as a binary state with log-odds accumulation, providing a probabilistic foundation for map consistency that handles uncertainty more robustly than deterministic distance-field approaches [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Current grid structure $\mathcal{G}$ and its log-odds sidecar $\ell$ of length $|\mathcal{G}|$ [S2, unofficial].
    *   LiDAR endpoints $P$ [S2, unofficial].
    *   Expansion radius $\rho$ for the topology shell [S2, unofficial].
    *   Bayesian increments $\ell_{hit}$ and $\ell_{miss}$ [S2, unofficial].
    *   Clamp band $[\ell_{min}, \ell_{max}]$ [S2, unofficial].
    *   Ray set $R$ [S2, unofficial].
*   **Outputs:**
    *   Updated grid $\mathcal{G}'$ [S2, unofficial].
    *   Updated log-odds sidecar $\ell'$ [S2, unofficial].

**Data Structures:**
*   **Grid $\mathcal{G}$:** A sparse voxel grid structure mapping spatial coordinates to voxel data [S2, unofficial].
*   **Log-odds sidecar $\ell$:** An array or parallel structure aligned with $\mathcal{G}$, storing the log-odds ratio for each voxel [S2, unofficial].

**Formulas:**
The core update rule for the log-odds ratio $L_p$ at point $x$ in map $m$ given measurements $z_{1:t}$ is [S1]:
$$ L_p(m_x | z_{1:t}) = L_p(m_x | z_{1:t-1}) + L_s(m_x | z_t) $$
where $m_x$ is the occupancy state at point $x$, $z_{1:t}$ is the sequence of beam endpoint measurements up to time $t$, $L_p$ is the posterior log-odds, and $L_s$ is the sensor model log-odds increment [S1].

**Parameters:**
*   $\ell_{hit}$: Log-odds increment for a hit (occupied) voxel. Typical values are not explicitly given in the sources [S2, unofficial].
*   $\ell_{miss}$: Log-odds increment for a miss (free) voxel. Typical values are not explicitly given in the sources [S2, unofficial].
*   $\rho$: Radius for expanding LiDAR endpoints to form the topology shell. Not explicitly given in the sources [S2, unofficial].
*   $\ell_{min}, \ell_{max}$: Clamping bounds to prevent numerical overflow or underflow. Not explicitly given in the sources [S2, unofficial].

**Steps:**
1.  **Build Topology Shell:** Create a set of voxels representing the surface by expanding the LiDAR endpoints $P$ by a ball of radius $\rho$ and converting to grid coordinates [S2, unofficial]:
    $$ \text{shell} \leftarrow \text{voxelsToGrid}(\text{LiDAREndpoints}(P) \oplus \text{ball}(\rho)) $$
2.  **Merge Grids:** Update the grid structure to include the new shell, ensuring all relevant voxels exist [S2, unofficial]:
    $$ \mathcal{G}' \leftarrow \text{mergeGrids}(\mathcal{G}, \text{shell}) $$
3.  **Inject Sidecar:** Initialize or copy the log-odds sidecar $\ell$ into the new grid structure $\mathcal{G}'$, initializing new voxels to $0$ [S2, unofficial]:
    $$ \ell' \leftarrow \text{inject}(\mathcal{G} \to \mathcal{G}', \ell, \text{init}=0) $$
4.  **Ray Walk and Accumulate:** For each ray $r \in R$ in parallel via HDDA ray-walk:
    a. For each voxel $v$ traversed by $r$:
    b. Determine the log-odds increment $\text{inc}$:
       $$ \text{inc} \leftarrow \begin{cases} \ell_{hit} & \text{if } v \text{ is an endpoint} \\ \ell_{miss} & \text{otherwise} \end{cases} $$
    c. Atomically add the increment to the sidecar:
       $$ \text{atomicAdd}(\ell'[v], \text{inc}) $$
5.  **Clamp:** Clamp the log-odds values to the valid range to prevent numerical issues [S2, unofficial]:
    $$ \ell' \leftarrow \text{clamp}(\ell', \ell_{min}, \ell_{max}) $$
6.  **Return:** Output $\mathcal{G}'$ and $\ell'$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bayesian_occupancy_update(grid, log_odds_sidecar, lidar_endpoints, rho, l_hit, l_miss, l_min, l_max, rays):
    # 1. Build topology shell: expand endpoints by ball of radius rho, convert to grid voxels
    shell = set()
    for pt in lidar_endpoints:
        for voxel in expand_by_ball(pt, rho):
            shell.add(voxel)

    # 2. Merge grids: union of existing and new shell voxels
    new_grid = set(grid) | shell

    # 3. Inject sidecar: map old log-odds to new grid, initialize new entries to 0
    new_log_odds = {v: log_odds_sidecar.get(v, 0.0) for v in new_grid}

    # 4. Ray walk and accumulate: process rays in parallel
    for ray in rays:
        for voxel in ray_walk(ray):
            inc = l_hit if voxel in lidar_endpoints else l_miss
            new_log_odds[voxel] += inc  # atomic add in parallel context

    # 5. Clamp values
    for v in new_log_odds:
        new_log_odds[v] = max(l_min, min(l_max, new_log_odds[v]))

    return new_grid, new_log_odds

def expand_by_ball(pt, rho):
    # Returns voxel coordinates within Euclidean distance rho of pt
    # Implementation depends on grid resolution; yields integer coordinates [G]
    pass

def ray_walk(ray):
    # Returns voxel coordinates traversed by ray using Hyperbolic Distance Driven Acceleration (HDDA)
    # Implementation yields coordinates along the ray path [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Numerical Overflow/Underflow:** Log-odds values can grow indefinitely with repeated observations. Clamping to $[\ell_{min}, \ell_{max}]$ is essential [S2, unofficial].
*   **Concurrency:** The atomic add operation is critical when processing rays in parallel to avoid race conditions on shared voxels [S2, unofficial].
*   **Endpoint Detection:** Correctly identifying which voxels are endpoints is crucial for assigning $\ell_{hit}$ vs $\ell_{miss}$ [S2, unofficial].

## Subtopics

### [Bayesian Update for First-Passage Probability with Uncertainty](24497-bayesian-update-for-first-passage-probability-with-uncertain.md)
This method calculates the first-passage probability $P(\mathcal{B}_{i-1}^\uparrow \mid s_i, \mathcal{A}_{i-1})$ by integrating the conditional first-passage probability over the uncertain previous state $s_{i-1}$ using a truncated Gaussian posterior. It sets itself apart from sibling methods by providing a closed-form analytical solution to the Bayesian update, explicitly propagating uncertainty in the previous state's signed distance value.

## Operating characteristics
*   **Time Complexity:** The complexity is dominated by the ray walking and atomic updates [S2, unofficial]. For $N$ voxels and $R$ rays, the complexity is roughly $O(R \cdot L)$ where $L$ is the average ray length, plus the overhead of grid merging and shell generation [S2, unofficial].
*   **Memory Complexity:** Requires storage for the grid structure and the log-odds sidecar [S2, unofficial]. The sparse nature of the grid helps manage memory for large environments [S1][S2, unofficial].
*   **Strengths:** Probabilistic consistency, handles uncertainty, efficient incremental updates [S1][S2, unofficial].
*   **Limitations:** Requires careful tuning of $\ell_{hit}$, $\ell_{miss}$, and clamping bounds. Sensitive to sensor noise and outliers if not properly modeled [S1][S2, unofficial].
*   **When to use:** Robotics volumetric mapping where probabilistic consistency and handling of uncertainty are critical [S1].
*   **When not to use:** When deterministic distance fields are sufficient and computational resources are extremely limited [S2, unofficial].

## Background
This method was introduced in the wavemap framework for robotics volumetric mapping [S1]. It builds on the Bayesian occupancy mapping principles from OctoMap [S2, unofficial] and integrates them with the multi-resolution wavelet framework [S1]. The approach allows for efficient mapping of large, unstructured environments by leveraging the sparsity and adaptability of wavelet-based representations [S1].

## Sources
[S1] Efficient volumetric mapping of multi-scale environments ..., https://www.roboticsproceedings.org/rss19/p065.pdf, fetched 2026-10-26
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
