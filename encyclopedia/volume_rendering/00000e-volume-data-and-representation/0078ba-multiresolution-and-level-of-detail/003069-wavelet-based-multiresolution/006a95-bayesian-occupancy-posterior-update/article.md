# Bayesian occupancy posterior update

Also called: Log-odds occupancy integration

## Overview
This method performs an incremental update of the map's Bayesian occupancy posterior when a new beam endpoint measurement arrives [S1]. It replaces the per-voxel update rule of the TSDF integrator while sharing the grow-then-inject scaffold [S2, unofficial]. It builds on [Wavelet-based Multiresolution](6266-wavelet-based-multiresolution.md) and is distinct from sibling methods like [Projecting Detail Coefficients](1802-projecting-detail-coefficients.md) by operating directly on log-odds sidecars rather than projecting wavelet detail coefficients.

## How it works
**Inputs and Outputs:**
*   Input: Sparse grid $G$; log-odds sidecar $\ell$ of length $|G|$; parameters $\Pi, \rho, \ell_{hit}, \ell_{miss}$; clamp band $[\ell_{min}, \ell_{max}]$ [S2, unofficial].
*   Output: Updated grid $G'$; updated log-odds sidecar $\ell'$ [S2, unofficial].

**Data Structures:**
*   $G$: Sparse grid structure storing voxel occupancy states [S2, unofficial].
*   $\ell$: Sidecar array storing log-odds values for each voxel in $G$ [S2, unofficial].
*   $R$: Set of rays derived from LiDAR endpoints [S2, unofficial].

**Steps:**
1.  **Build Topology Shell:** Create a shell of voxels from LiDAR endpoints expanded by a ball of radius $\rho$:
    $$ \text{shell} \leftarrow \text{voxelsToGrid}(\text{LiDAREndpoints}(P) \oplus \text{ball}(\rho)) $$ [S2, unofficial].
2.  **Merge Grids:** Merge the current grid with the shell to ensure all relevant voxels exist in the new topology:
    $$ G' \leftarrow \text{mergeGrids}(G, \text{shell}) $$ [S2, unofficial].
3.  **Inject Sidecar:** Initialize the new sidecar $\ell'$ by injecting the old sidecar $\ell$ into $G'$, initializing missing values to $0$:
    $$ \ell' \leftarrow \text{inject}(G \to G', \ell, \text{init}=0) $$ [S2, unofficial].
4.  **Ray Walk and Update:** For each ray $r \in R$ in parallel via HDDA ray-walk, for each voxel $v$ traversed by $r$, determine the log-odds increment $\text{inc} \leftarrow r.\text{isEndpoint}(v) ? \ell_{hit} : \ell_{miss}$; atomically add to the sidecar:
    $$ \text{atomicAdd}(\ell'[v], \text{inc}) $$ [S2, unofficial].
5.  **Clamp:** Clamp the log-odds values to the specified band to bound numerical precision:
    $$ \ell' \leftarrow \text{clamp}(\ell', \ell_{min}, \ell_{max}) $$ [S2, unofficial].
6.  **Return:** Return the updated grid $G'$ and sidecar $\ell'$ [S2, unofficial].

**Formula:**
The Bayesian occupancy posterior $p(m_x | z_{1:t})$ at point $x$ in map $m$ is updated incrementally using log-odds addition:
$$ L_p(m_x | z_{1:t}) = L_p(m_x | z_{1:t-1}) + L_s(m_x | z_t) $$
Where:
*   $m_x$: Occupancy state at point $x$ [S1].
*   $z_{1:t}$: Sequence of beam endpoint measurements up to time $t$ [S1].
*   $L_p$: Log-odds of the posterior probability [S1].
*   $L_s$: Log-odds of the sensor model increment [S1].

**Parameters:**
*   $\rho$: Radius for expanding LiDAR endpoints into a topology shell [S2, unofficial].
*   $\ell_{hit}$: Log-odds increment for a hit (occupied) voxel [S2, unofficial].
*   $\ell_{miss}$: Log-odds increment for a miss (free) voxel [S2, unofficial].
*   $\ell_{min}, \ell_{max}$: Clamp band for log-odds values to prevent saturation [S2, unofficial].

**Edge Cases and Pitfalls:**
*   Precision: Atomic operations are required for parallel updates to avoid race conditions when multiple rays traverse the same voxel [S2, unofficial].
*   Boundaries: The clamp band prevents numerical overflow or underflow of log-odds values during repeated updates [S2, unofficial].
*   Degenerate Input: Rays with zero-length or identical endpoints require standard DDA fallbacks to avoid division-by-zero in traversal [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def log_odds_occupancy_integration(grid, log_odds_sidecar, rays, rho, l_hit, l_miss, l_min, l_max):
    # 1. Build topology shell: voxelsToGrid(LiDAREndpoints(P) ⊕ ball(ρ))
    shell_voxels = set()
    for ray in rays:
        p = ray.endpoint
        for dx in range(-rho, rho + 1):
            for dy in range(-rho, rho + 1):
                for dz in range(-rho, rho + 1):
                    if dx*dx + dy*dy + dz*dz <= rho*rho:
                        shell_voxels.add((p.x + dx, p.y + dy, p.z + dz))

    # 2. Merge grids: mergeGrids(G, shell)
    new_grid = dict(grid)
    for v in shell_voxels:
        if v not in new_grid:
            new_grid[v] = None

    # 3. Inject sidecar: inject(G → G', ℓ, init=0)
    new_log_odds = {v: log_odds_sidecar.get(v, 0.0) for v in new_grid}

    # 4. Ray walk and update: foreach ray r ∈ R in parallel via HDDA ray-walk
    for ray in rays:
        voxels = ray.dda_walk()  # Standard DDA traversal returning voxel indices [G]
        for v in voxels:
            inc = l_hit if ray.is_endpoint(v) else l_miss
            new_log_odds[v] = new_log_odds.get(v, 0.0) + inc

    # 5. Clamp: clamp(ℓ', ℓ_min, ℓ_max)
    for v in new_log_odds:
        new_log_odds[v] = max(l_min, min(l_max, new_log_odds[v]))

    return new_grid, new_log_odds
```

## Subtopics

### [Bayesian Update for First-Passage Probability with Uncertainty](24497-bayesian-update-for-first-passage-probability-with-uncertain.md)
This method calculates the first-passage probability $P(\mathcal{B}_{i-1}^\uparrow \mid s_i, \mathcal{A}_{i-1})$ by integrating the conditional first-passage probability over the uncertain previous state $s_{i-1}$ using a truncated Gaussian posterior. It sets itself apart from sibling methods by providing a closed-form analytical solution to the Bayesian update, explicitly propagating uncertainty in the previous state's signed distance value.

## Operating characteristics
*   **Measured Performance:** Applied in the wavemap framework for robotics volumetric mapping [S1]. Occupancy is the smallest of the integrators at approximately 430 lines in one custom kernel [S2, unofficial].
*   **Strengths:** Provides a mathematically sound probabilistic update rule that naturally handles uncertainty and sensor noise without requiring heuristic weighting [S1].
*   **Limitations:** Requires atomic operations for parallel voxel updates, which can introduce contention on high-resolution grids [S2, unofficial].

## Background
Originated in the wavemap framework for robotics volumetric mapping [S1]. It shares the grow-then-inject scaffold and replaces the per-voxel update rule of the TSDF integrator following OctoMap [S2, unofficial].

## Sources
[S1] Efficient volumetric mapping of multi-scale environments ..., https://www.roboticsproceedings.org/rss19/p065.pdf, fetched 2026-10-26
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
