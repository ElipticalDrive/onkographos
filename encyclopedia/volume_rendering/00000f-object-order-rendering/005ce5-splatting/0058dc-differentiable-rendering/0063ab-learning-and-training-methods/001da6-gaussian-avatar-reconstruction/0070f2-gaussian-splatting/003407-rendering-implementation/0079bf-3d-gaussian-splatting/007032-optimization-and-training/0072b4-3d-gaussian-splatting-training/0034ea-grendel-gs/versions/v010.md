# Grendel-GS
## Overview
Grendel-GS is an out-of-core and distributed optimization method for training 3D Gaussian Splatting that partitions the Gaussian list across multiple GPUs [S1, unofficial]. It solves the memory bottleneck of large-scale scenes by allowing each GPU to render its own subset of Gaussians and combining results via inter-GPU communication at partition boundaries [S1, unofficial]. Unlike [TideGS](7350-tidegs.md), which operates on a single machine using disk as a cache, Grendel-GS distributes the parameter store across a GPU cluster [S1, unofficial].
## How it works
**Inputs and Outputs:** The method takes 3D Gaussians, camera poses, and training images as input, and outputs optimized Gaussian parameters; specific input/output formats are not given in the sources [S1, unofficial].
**Data Structures:** The global Gaussian list $\mathcal{G}$ is partitioned into $K$ subsets $\mathcal{G}_1, \dots, \mathcal{G}_K$, one for each GPU $k \in \{1, \dots, K\}$ [S1, unofficial]. Each GPU $k$ maintains a local buffer containing $\mathcal{G}_k$ [S1, unofficial].
**Steps:**
1. **Partitioning:** Distribute the total Gaussian primitives across $K$ GPUs. The partitioning strategy is not specified in the sources [S1, unofficial].
2. **Local Rendering:** For each training image, each GPU $k$ renders the contribution of its local subset $\mathcal{G}_k$ using standard 3DGS rasterization [G].
3. **Inter-GPU Communication:** At partition boundaries, partial renders are communicated between GPUs to combine results [S1, unofficial].
4. **Gradient Update:** Gradients are computed and applied to the local Gaussian parameters on each GPU. The synchronization mechanism for Gaussians spanning partitions is not specified in the sources [S1, unofficial].
**Parameters:** The number of GPUs $K$, the partitioning scheme, and the boundary Gaussians and communication overhead are not given in the sources [S1, unofficial].
**Edge Cases:** Boundary Gaussians and communication overhead are not given in the sources [S1, unofficial].
## Subtopics

### [TideGS](7350-tidegs.md)
TideGS is a fully out-of-core optimization framework for training 3D Gaussian Splatting (3DGS) that enables training with over one billion primitives on a single GPU with limited VRAM. It sets itself apart by operating on a single machine and treating GPU VRAM as a high-bandwidth working-set cache rather than a persistent parameter store, making it preferable when multi-GPU infrastructure is unavailable.

## Operating characteristics
Memory scales with the number of GPUs, allowing training on scenes that exceed single-GPU VRAM [S1, unofficial]. Performance metrics are not given in the sources [S1, unofficial]. Strengths include enabling training of extremely large-scale scenes [S1, unofficial]. Limitations include the requirement for multi-GPU infrastructure and complex synchronization [S1, unofficial].
## Background
Grendel-GS is introduced as a method for out-of-core and distributed optimization of 3D Gaussian Splatting [S1, unofficial]. It is cited in the context of scaling 3DGS to very large scenes, alongside other methods like CLM and TideGS [S1, unofficial].
## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
