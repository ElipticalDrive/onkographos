# Sparse Domain Decomposition with Expert Networks

Also called: Neural Sparse Volume Representation, NeuralVDB MoE

## Overview
Sparse Domain Decomposition with Expert Networks (NeuralVDB) is a hybrid method that encodes sparse volumetric data by combining explicit hierarchical tree structures (VDB) with implicit neural representations for voxel values and topology [S1, unofficial]. It solves the problem of high memory consumption in standard sparse volumes by replacing stored values with trained neural networks, enabling high-resolution storage and random access while maintaining compatibility with existing VDB pipelines [S1, unofficial]. Unlike standard neural implicit representations that require normalized input spaces, NeuralVDB deliberately over-fits to the input volume to memorize it, trading statistical generalization for the flexibility to handle arbitrary input domains [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Arbitrary sparse volumetric data containing scalar, vector, or binary mask values [S1, unofficial].
- **Output:** A NeuralVDB structure consisting of a sparse tree hierarchy and a set of expert neural networks (MLPs) and gate functions associated with subdomains [S1, unofficial].

**Data Structures:**
- The method uses a hierarchical VDB structure, specifically a Hash grid [S1, unofficial].
- The notation `[Hash, 5, 4,NN(3)]` denotes a configuration where neural networks are applied only to the leaf nodes (level 0) of a 5-level tree [S1, unofficial].
- The tree structure consists of a sparse hash root followed by three dense levels with logarithmic sizes 5, 4, 3, corresponding to domains of $4096^3$, $128^3$, and $8^3$ [S1, unofficial].
- The alternative notation `[Hash, 5,NN(4),NN(3)]` applies neural networks heuristically to the two lower levels to achieve a smaller memory footprint at the cost of slower access [S1, unofficial].
- Expert networks are Multi-Layer Perceptrons (MLPs) that partition the entire coordinate span of the sparse volume into partially overlapping subdomains [S1, unofficial].
- Each MLP maps floating-point voxel coordinates $(x, y, z)$ to the relevant value type of the VDB tree [S1, unofficial].
- Gate functions are non-learnable clamped tent functions that define the influence of each subdomain, including a halo region for overlap [S1, unofficial].

**Algorithm Steps:**
1. Partition the entire coordinate span of the sparse volume into partially overlapping subdomains [S1, unofficial].
2. For each subdomain, initialize an MLP [S1, unofficial].
3. For scalar and vector values, configure the MLP as a regression network [S1, unofficial].
4. For binary masks indicating active value or child status, configure the MLP as a classifier [S1, unofficial].
5. Optimize the MLPs using a mean squared error (MSE) loss function [S1, unofficial].
6. Scale SDF targets to the range $[-1, 1]$ during training [S1, unofficial].
7. Keep density volume targets in their original range $[0, 1]$ during training [S1, unofficial].
8. Train concurrently on multiple GPUs by assigning groups of subdomains to each GPU [S1, unofficial].
9. Activation functions are chosen heuristically based on volume complexity; Fourier Feature Mappings (FFM) are used for the examples in Figures 5 and 7 [S1, unofficial].
10. For in-memory random access, query the VDB tree structure [S1, unofficial].
11. If a query point falls into a tile (non-voxel), prune the query [S1, unofficial].
12. Pass the input coordinates to the gate functions and expert networks [S1, unofficial].
13. Examine the gate function first to determine which networks to invoke, and only compute for networks with non-zero gate values [S1, unofficial].
14. A single input coordinate can activate multiple gate functions (up to eight) due to overlapping halos [S1, unofficial].
15. Average the evaluated values weighted by the gate functions to produce the final output [S1, unofficial].
16. For temporal sequences, initialize the encoder for the current frame using converged neural network weights from the previous frame to boost performance and temporal coherence [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def query_neural_vdb(point, tree, subdomains):
    # 1. Traverse VDB tree for random access
    node = tree.traverse(point)
    if node.is_tile():
        return None  # Prune non-voxel queries
    
    # 2. Identify active subdomains via gate functions
    active_contributions = []
    for sub in subdomains:
        weight = sub.gate_function(point)
        if weight > 0:
            active_contributions.append((sub, weight))
            
    # 3. Weighted sum of expert outputs (max 8 active due to halos)
    weighted_sum = 0.0
    total_weight = 0.0
    for sub, weight in active_contributions:
        expert_val = sub.expert_network(point)
        weighted_sum += weight * expert_val
        total_weight += weight
        
    # 4. Average weighted values
    if total_weight > 0:
        return weighted_sum / total_weight
    return None
```

**Formulas:**
- Mean Squared Error (MSE) loss for regression:
  $$L_{MSE}(f, \hat{f}) = \frac{1}{N} \sum_{i=1}^N (f - \hat{f}_i)^2$$
  where $f$ is the target value, $\hat{f}_i$ is the predicted value for the $i$-th sample, and $N$ is the number of samples [S1, unofficial].
- Expert network output combination:
  $$\hat{y} = \sum_{k=1}^n G(\mathbf{x})_k E_k(\mathbf{x})$$
  where $n$ is the number of subdomains, $G(\mathbf{x})_k$ is the gate function for subdomain $k$, $E_k(\mathbf{x})$ is the expert network output for subdomain $k$, and $\hat{y}$ is the final output (child/active mask or voxel value) [S1, unofficial].
- Modified Chamfer Distance (mCD) for level set evaluation:
  $$mCD = \frac{1}{2N_1} \sum_{i=1}^{N_1} SDF_2(\mathbf{v}_{1,i}) + \frac{1}{2N_2} \sum_{i=1}^{N_2} SDF_1(\mathbf{v}_{2,i})$$
  where $\mathbf{v}_1 \in V_1$ and $\mathbf{v}_2 \in V_2$ are sampling points extracted from the ground truth and reconstructed SDFs respectively, and $N_1, N_2$ are the point counts [S1, unofficial].

**Parameters:**
- **Maximum active gate functions:** 8 per coordinate [S1, unofficial].
- **Target Error Metrics:**
  - For narrowband level sets (SDF): Intersection of Union (IoU) > 99% [S1, unofficial].
  - For density volumes: Root Mean Squared Error (RMSE) < 0.1 [S1, unofficial].
- **Temporal Warm-starting:** Initialize the encoder for the current frame using converged weights from the previous frame [S1, unofficial].
- **Multi-GPU Heuristic:** Use multiple GPUs if average active voxels $\times$ number of blocked ranges $\ge 200 \times$ number of GPUs [S1, unofficial].
- **Blocked Range Size:** $512^3$ for job distribution [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Overlapping Halos:** Multiple gate functions may activate for a single coordinate [S1, unofficial]. This is handled by averaging the weighted outputs [S1, unofficial].
- **Load Balancing:** Sub-linear strong-scaling in multi-GPU encoding/decoding occurs due to sequential steps (file I/O, domain decomposition, gathering) and poor load balancing from imbalanced subdomains [S1, unofficial].
- **Reconstruction Error:** The method is lossy for values (but preserves topology), resulting in "blobby" error patterns on iso-surfaces [S1, unofficial].

## Subtopics

### [Offline Sequential Reconstruction](8790-offline-sequential-reconstruction.md)
Offline Sequential Reconstruction decodes a NeuralVDB representation into a standard VDB tree in a single sequential pass, prioritizing memory efficiency over reconstruction time. It targets offline storage and low-bandwidth network transmission where the entire volume must be reconstructed into memory. Unlike online random access methods, it does not support immediate point queries without full reconstruction, but achieves a smaller in-memory footprint by compressing the lower VDB hierarchy with neural networks.

## Operating characteristics
**Time and Memory Complexity:**
- **Memory:** NeuralVDB achieves significant compression ratios [S1, unofficial]. For SDF models, compression ratios up to 61.2 are achieved with `[Hash, 5,NN(4),NN(3)]` [S1, unofficial]. For density volumes, ratios as high as 140.9 (Chameleon model) are possible [S1, unofficial]. The `[Hash, 5, 4,NN(3)]` variant reduces size to 6.268% of the original VDB [S1, unofficial].
- **Random Access:** NeuralVDB random access is more expensive than NanoVDB's nearest neighbor and tri-linear interpolation, but similar to third-order (tri-cubic) interpolation and cheaper than pure neural network predictions [S1, unofficial].
- **Encoding/Decoding:** Sub-linear strong-scaling on multiple GPUs occurs due to sequential steps and load balancing issues [S1, unofficial].

**Measured Performance:**
- **Hardware:** Experiments run on NVIDIA RTX A40 GPUs and AMD EPYC 7502 CPUs [S1, unofficial].
- **Rendering:** Bunny model ray-marching times are 75 ms (zeroth-order), 97 ms (first-order), and 1660 ms (third-order) for `[Hash, 5, 4, 3]`, compared to 1316 ms for `[Hash, 5, 4,NN(3)]` [S1, unofficial].
- **Temporal Boost:** Performance boosts of 2.4x (LeVeque's Test), 2.5x (Smoke Plume), 1.6x (Ship Breach), 1.2x (Dust Impact), and 3.1x (Tornado) are achieved using temporal warm-starting [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** High memory efficiency, compatibility with existing VDB pipelines, faster random access than pure neural methods, and support for temporal coherence [S1, unofficial].
- **Limitations:** Lossy compression leads to "blobby" errors, sub-linear scaling on multi-GPU setups, and slower random access than standard sparse interpolation methods [S1, unofficial].

## Background
NeuralVDB was implemented in C++17 using CUDA and PyTorch, based on concepts from NanoVDB and OpenVDB [S1, unofficial]. It addresses the limitations of earlier neural-implicit representations (e.g., DeepSDF) that require normalized input spaces, by over-fitting to the input volume to allow arbitrary inputs [S1, unofficial]. The method distinguishes itself from sparsely-gated Mixture of Experts (MoE) by using non-learnable gate functions [S1, unofficial].

## Sources
[S1] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks, https://www.youtube.com/watch?v=IfgeduMv_ns, fetched 2026-11-04 (unofficial)
