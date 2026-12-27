# Per-sample LOD selection

Also called: Adaptive LOD Sampling, Per-sample Level of Detail

## Overview
Per-sample LOD selection is a volume ray marching optimization where the required data resolution is determined on a per-sample basis [S1]. Rays automatically determine the locally required data resolution during ray-casting [S1]. It builds on [Volume Ray Marching Optimization](14309-volume-ray-marching-optimization.md) [S1].

## How it works
**Inputs:** Not given in the sources.
**Outputs:** Not given in the sources.
**Data Structures:** The method operates on a hierarchical data structure (e.g., octree or brick-based structure) where nodes or bricks contain volume data at various resolutions [S1]. Exact layouts, fields, sizes, and bit packing are Not given in the sources.
**Steps:**
1. Cast a ray through the volume and iterate along its path [S1].
2. For each sample position along the ray, determine the required LOD level based on local scene complexity [S1].
3. Retrieve volume data at the determined LOD level [S1].
4. If using discrete LOD, apply tri-linear interpolation to the data from the single selected LOD level [S1].
5. If using fractional LOD, apply "quad-linear" interpolation by interpolating between data from two neighboring LOD levels [S1].
6. Accumulate color and opacity using standard volume rendering compositing [G].
**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:** Empty space bricks can be identified via missing subtrees, marked tree nodes, or page table flags and safely skipped during ray-casting [S1].

## Subtopics

### LoD-aware Stratified Sampling
A scene sampling scheme that samples scene models via multiple steps: uninformed stratified sampling, stochastic filtering, and opacity-based filtering [S2, unofficial]. It adapts sampling density to the Level of Detail (LoD) of the Sparse Voxel Octree (SVO) [S2, unofficial]. For each ray $r$, it creates sampling points $s_{r,i}$ via stratified sampling, randomly distributing points within each SVO node intersected by $r$ while ensuring sampling density depends on the side length of the intersected node [S2, unofficial]. The ideal tree depth $d$ is inferred using the Nyquist sampling theorem, similar to general SVO field queries via Eq. 6 (not detailed here), to find the node with highest LoD still free of aliasing [S2, unofficial]. The constant relative sampling density factor $k$ is set to 8 samples per node edge length [S2, unofficial]. If no tree node is allocated at the inferred depth, the ray depth interval is treated as free space [S2, unofficial]. Special case: if the SVO is still being built up and traversal reaches the global maximum depth, a coarser higher level node is returned for sampling instead of treating it as free space [S2, unofficial].

## Operating characteristics
Reduces computational cost by skipping empty space bricks identified via missing subtrees, marked tree nodes, or page table flags [S1]. Demonstrated on large-scale datasets such as a 90 GB electron microscopy volume [S1].

## Background
The method was introduced in the context of GPU-based large-scale volume visualization [S1]. It builds on earlier work in empty space skipping and brick-based rendering [S1]. The approach was demonstrated on a 90 GB electron microscopy volume [S1]. Both discrete LOD with tri-linear interpolation and fractional LOD with quad-linear interpolation are described [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
