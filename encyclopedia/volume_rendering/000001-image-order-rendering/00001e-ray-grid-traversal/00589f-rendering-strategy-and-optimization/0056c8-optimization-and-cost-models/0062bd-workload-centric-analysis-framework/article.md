# Workload-Centric Analysis Framework

Also called: 5-count model, N-resident to N-blend pipeline

## Overview
The Workload-Centric Analysis Framework connects individual rendering optimizations to their system effects by tracing the forward rendering path through five specific workload counts: $N_{resident}$, $N_{active}$, $N_{pair}$, $N_{eval}$, and $N_{blend}$ [S1, unofficial]. It solves the problem of predicting how a specific optimization impacts overall performance by accounting for the non-linear ratios between stages, which vary with scene content, viewpoint, resolution, tile configuration, selection policy, and backend semantics [S1, unofficial].

## How it works
The framework models the rendering pipeline as a sequence of five stages, where each stage produces a count representing a specific subset of work items [S1, unofficial]. The counts are defined as follows:

1. **$N_{resident}$**: The count of Gaussians stored in the rendering memory pool and directly accessible to the renderer [S1, unofficial]. The memory tier (device-local, unified, or host-mapped) must be reported [S1, unofficial]. In hierarchical or streamed systems, Gaussians outside the measured rendering pool are excluded [S1, unofficial].
2. **$N_{active}$**: The count of Gaussians retained after frame selection, visibility culling, and projected-footprint tests [S1, unofficial]. This is the post-projection count of distinct Gaussians producing at least one materialized association [S1, unofficial]. It excludes rejected inputs that still incurred Projection work [S1, unofficial].
3. **$N_{pair}$**: The count of Gaussian–tile association records created during the Sorting stage, where projected footprints are expanded [S1, unofficial]. One active Gaussian can generate several records [S1, unofficial]. Depth ordering reorganizes the records without changing their number [S1, unofficial].
4. **$N_{eval}$**: The count of Gaussian response or contribution tests executed by pixel threads traversing tile lists [S1, unofficial]. A rejected candidate still counts because its test has already run [S1, unofficial].
5. **$N_{blend}$**: The count of contributions that pass the tests and update pixel color and transmittance [S1, unofficial]. Within the same frame and backend, $N_{blend} \le N_{eval}$ [S1, unofficial].

**Formulas and Bounds**
Ideal lossless prefiltering leaves $N_{blend}$ unchanged [S1, unofficial]. The theoretical lower bound is reached when $N_{eval} = N_{blend}$, meaning every non-contributing candidate is rejected before evaluation [S1, unofficial]. Work performed by prefiltering must be accounted for separately from the savings in $N_{eval}$ or $N_{blend}$ [S1, unofficial].

**Pseudocode**
The following pseudocode illustrates the logical flow of the counts. It assumes a standard Gaussian Splatting backend where Gaussians are projected, sorted, and evaluated per pixel.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_workload(gaussians, tiles, pixels):
    # Stage 1: Resident Count
    N_resident = len(gaussians)

    # Stage 2: Active Count
    active = []
    for g in gaussians:
        # Projection work occurs for all candidates
        if g.visible and g.has_footprint:
            active.append(g)
    N_active = len(active)

    # Stage 3: Pair Count
    records = []
    for g in active:
        for t in tiles:
            if g.overlaps_tile(t):
                records.append((g, t))
    N_pair = len(records)
    # Depth ordering reorganizes records but does not change N_pair

    # Stage 4: Evaluation Count
    N_eval = 0
    for p in pixels:
        candidates = [(g, t) for g, t in records if t.id == p.tile_id]
        for c in candidates:
            N_eval += 1
            # Contribution test executes regardless of outcome

    # Stage 5: Blend Count
    N_blend = 0
    for p in pixels:
        candidates = [(g, t) for g, t in records if t.id == p.tile_id]
        for c in candidates:
            if c.g.alpha > 0.01:
                N_blend += 1
    return N_resident, N_active, N_pair, N_eval, N_blend
```

**Parameters and Pitfalls**
*   **Memory Tier**: The definition of $N_{resident}$ depends on the memory tier [S1, unofficial].
*   **Non-Monotonic Ratios**: Reducing one count (e.g., $N_{active}$) does not necessarily reduce later counts (e.g., $N_{eval}$) proportionally [S1, unofficial].
*   **System Cost**: The five counts describe stored Gaussians and rendering operations, but system cost also depends on work per item, transfers, synchronization, temporary buffers, cached results, and optimizer data [S1, unofficial]. Backward computation and parameter updates add further cost [S1, unofficial].

## Operating characteristics
The framework is an analytical model rather than an executable algorithm [S1, unofficial]. It highlights that the cost of the rendering pipeline is dominated by the stage with the highest work-per-item cost multiplied by its count [S1, unofficial]. Since $N_{eval}$ can be significantly larger than $N_{blend}$, optimizations targeting $N_{eval}$ (like prefiltering) are critical [S1, unofficial]. $N_{resident}$ determines the memory footprint [S1, unofficial]. The framework provides a standardized vocabulary for comparing optimizations across different backends and hardware [S1, unofficial]. It exposes the disconnect between culling effectiveness ($N_{active}$) and actual evaluation savings ($N_{eval}$) [S1, unofficial]. Reducing a count saves time or resources only when the implementation performs fewer computations, accesses, synchronization events, or updates [S1, unofficial].

## Background
The Workload-Centric Analysis Framework was introduced in the paper "From Splats to Silicon: Rethinking Computational Efficiency of 3DGS" [S1, unofficial]. It emerged from the need to systematically evaluate the efficiency of 3D Gaussian Splatting rendering pipelines, which involve complex interactions between projection, sorting, and evaluation stages [S1, unofficial]. The framework addresses the gap in understanding how individual optimizations propagate through the rendering stack, providing a structured way to measure and compare computational efficiency [S1, unofficial].

## Sources
[S1] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
