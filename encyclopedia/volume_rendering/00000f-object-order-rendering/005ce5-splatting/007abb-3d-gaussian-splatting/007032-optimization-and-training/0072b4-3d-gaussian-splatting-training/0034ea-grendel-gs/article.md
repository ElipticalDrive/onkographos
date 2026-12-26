# Grendel-GS
## Overview
Grendel-GS is an out-of-core and distributed optimization method for training 3D Gaussian Splatting that partitions the Gaussian list across multiple GPUs [S1, unofficial]. It solves the memory bottleneck of large-scale scenes by allowing each GPU to render its own subset of Gaussians and combining results via inter-GPU communication at partition boundaries [S1, unofficial]. Unlike [TideGS](7350-tidegs.md), which operates on a single machine using disk as a cache, Grendel-GS distributes the parameter store across a GPU cluster [S1, unofficial].
## How it works
**Inputs and Outputs:** Not given in the sources.
**Data Structures:** The global Gaussian list is partitioned into subsets assigned to each GPU [S1, unofficial]. Exact layouts and partitioning strategies are not given in the sources.
**Steps:**
1. Partition the Gaussian list across $K$ GPUs [S1, unofficial].
2. Each GPU renders its assigned subset of Gaussians for the current camera view [S1, unofficial].
3. Partial render results are combined via inter-GPU communication at partition boundaries [S1, unofficial].
4. Gradients are computed and applied to the local Gaussian parameters [G].
**Formulas:** Not given in the sources.
**Parameters:** The number of GPUs $K$, partitioning scheme, and communication overhead are not given in the sources.
**Edge Cases:** Boundary Gaussian handling and communication overhead are not given in the sources.
## Subtopics

### [TideGS](7350-tidegs.md)
TideGS is a fully out-of-core optimization framework for training 3D Gaussian Splatting (3DGS) that enables training with over one billion primitives on a single GPU with limited VRAM. It sets itself apart by operating on a single machine and treating GPU VRAM as a high-bandwidth working-set cache rather than a persistent parameter store, making it preferable when multi-GPU infrastructure is unavailable.

## Operating characteristics
Memory scales with the number of GPUs, allowing training on scenes that exceed single-GPU VRAM [S1, unofficial]. Performance metrics are not given in the sources. Strengths include enabling training of extremely large-scale scenes [S1, unofficial]. Limitations include the requirement for multi-GPU infrastructure [S1, unofficial].
## Background
Grendel-GS is introduced as a method for out-of-core and distributed optimization of 3D Gaussian Splatting [S1, unofficial]. It is cited in the context of scaling 3DGS to very large scenes, alongside other methods like CLM and TideGS [S1, unofficial].
## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
