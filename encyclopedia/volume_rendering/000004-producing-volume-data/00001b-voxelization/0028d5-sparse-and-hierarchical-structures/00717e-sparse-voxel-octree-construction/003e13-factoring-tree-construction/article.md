# Factoring Tree Construction

Also called: Bucket Factorization for Octrees, Factored Octree Construction

## Overview
Factoring Tree Construction organizes a frozen, trained Gaussian Splatting model into a hierarchical data structure to serve varying hardware budgets in real-time [S1, unofficial]. It partitions space into leaves, splits planks into scale bands, and factors buckets into equivalent planks that conserve physical moments [S1, unofficial]. It differs from standard sparse voxel octrees by explicitly factoring buckets into equivalent planks that preserve weighted volume, centroid, and inertia, enabling lossy compression without visible degradation [S1, unofficial].

## How it works
**Inputs:** A frozen trained model consisting of raw planks (oriented boxes with half-extents $h = 3\sigma$ weighted by opacity) [S1, unofficial].
**Outputs:** A GPU octree where every (node, band) pair owns one equivalent plank, with raw planks remaining available in Morton order for the finest tier [S1, unofficial].

**Data Structures:**
1. **GPU Octree:** Internal nodes aggregate bottom-up; leaves serve as pure spatial indexing [S1, unofficial].
2. **Equivalent Plank:** A single primitive representing a bucket [S1, unofficial]. It conserves weighted volume $W$, centroid $c^*$, and inertia $T^*$ [S1, unofficial]. Spherical Harmonic (SH) colors enter as weighted first moments [S1, unofficial].
3. **Raw Planks:** Stored in Morton order, accessible for the finest tier [S1, unofficial].

**Steps:**
1. **Partition Space:** Use a GPU octree to partition the scene space into leaves [S1, unofficial].
2. **Split into Scale Bands:** Within each leaf, split the raw planks into scale bands $\ell$ based on their size $s$ and a base size $s_{base}$:
   $$ \ell = \lfloor \log_2 (s/s_{base}) \rfloor $$
   [S1, unofficial]
3. **Bucketing:** Within each (leaf, band) pair, Morton-order the planks and cut them into consecutive buckets [S1, unofficial].
4. **Factor Buckets:** For each bucket, create one equivalent plank [S1, unofficial]. This aggregation conserves the weighted volume $W$, centroid $c^*$, and inertia $T^*$ [S1, unofficial]. SH coefficients are aggregated as weighted first moments [S1, unofficial].
5. **Aggregate Bottom-Up:** Propagate the equivalent planks up the octree so that every (node, band) pair owns exactly one equivalent plank [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_factoring_tree(raw_planks, s_base):
    # 1. Partition space into leaves using a GPU octree
    octree = build_gpu_octree(raw_planks)
    
    # 2. Split planks into scale bands within each leaf
    for leaf in octree.leaves:
        for plank in leaf.planks:
            plank.band = floor(log2(plank.size / s_base))
            
    # 3. Morton-order planks and cut into consecutive buckets per (leaf, band)
    for leaf in octree.leaves:
        for band in leaf.bands:
            band.planks.sort(key=lambda p: p.morton_code)
            band.buckets = cut_into_consecutive_buckets(band.planks)
            
    # 4. Factor each bucket into one equivalent plank
    for leaf in octree.leaves:
        for band in leaf.bands:
            for bucket in band.buckets:
                bucket.equivalent_plank = factor_bucket(bucket)
                # Conserves weighted volume W, centroid c*, inertia T*
                # SH colors enter as weighted first moments
                
    # 5. Aggregate bottom-up so every (node, band) owns one equivalent plank
    for node in octree.nodes_bottom_up():
        for band in node.bands:
            node.equivalent_planks[band] = aggregate_planks(node.children, band)
            
    return octree
```

**Parameters:**
* $s_{base}$: Base size for scale band calculation. Not given in the sources.
* $\sigma$: Standard deviation of the Gaussian; half-extents are $h = 3\sigma$ [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Scale Truncation:** Primitives whose projected footprint falls below the pixel scale can be dropped or collapsed with bounded image error [S1, unofficial].
* **Budget Allocation:** Coarser scale bands require exponentially more budget than finer ones per the $K_j s_j / d_j$ law [S1, unofficial].
* **Precision:** The factoring process relies on moment conservation; precision loss in $W$, $c^*$, or $T^*$ may cause visible artifacts, though error bounds are theoretically guaranteed [S1, unofficial].

## Subtopics

### Pixel-footprint scheduler
A per-view selection mechanism that serves exactly the working set of primitives that fits the available memory, based on pixel footprint [S1, unofficial]. It applies a footprint rule per tile $j$ (with regularity $K_j$, extent $s_j$, and distance $d_j$) to determine level selection according to Corollary 10 [S1, unofficial]. The footprint threshold $t$ determines if a primitive can be dropped or collapsed, calculated as:
$$ t = c \cdot d / f $$
where $c$ is a constant, $d$ is distance, and $f$ is focal length (or pixel scale) [S1, unofficial]. This scheduler operationalizes the budget allocation law $N_j^*(v) \propto K_j s_j / d_j$ [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Construction involves Morton ordering, bucketing, and bottom-up aggregation; exact asymptotic complexity is not given in the sources.
* **Memory Complexity:** The structure reduces memory footprint by factoring multiple primitives into single equivalent planks at coarser levels, allowing the model to fit within hardware budgets [S1, unofficial].
* **Performance:** Designed for real-time rendering on consumer GPUs, serving varying budgets across render farms, desktops, laptops, and VR headsets [S1, unofficial].
* **Strengths:** Enables real-time large-scale rendering by dynamically selecting the appropriate level of detail based on view-dependent footprint and available memory [S1, unofficial].
* **Limitations:** Requires a frozen trained model; the factoring process introduces approximation error, though bounded by union-volume estimates and adaptive-approximation rates [S1, unofficial].
* **When to use:** When deploying large-scale Gaussian Splatting models on hardware with strict memory constraints and requiring real-time performance [S1, unofficial].
* **When not to use:** Not given in the sources.

## Background
Originating from the "Budgeted-GS" paper, this method addresses the challenge of serving a fixed budget across varying hardware and view conditions [S1, unofficial]. It is grounded in union-volume estimates for unions of convex sets and classical adaptive-approximation rates [S1, unofficial]. The method was introduced to allow a single trained model to serve diverse devices, from render farms to VR headsets, by removing redundancy without visible loss [S1, unofficial].

## Sources
[S1] Budgeted-GS: Real-Time Large-Scale Gaussian Splatting via Factoring LOD, https://arxiv.org/abs/2610.03162, fetched 2026-10-29 (unofficial)
