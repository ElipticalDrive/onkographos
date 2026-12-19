# Sparse Field Training

Also called: Active Voxel Sampling, VDB-based Sparse Training

## Overview
Sparse Field Training is a method for optimizing value regression Multi-Layer Perceptrons (MLPs) by restricting training data to the "active" voxels of an existing VDB grid, thereby excluding inactive background values [S1][S2, unofficial]. It distinguishes itself from dense-grid methods by explicitly managing sparsity through voxel inactivation during fine training, allowing the model to focus learning capacity on significant content while implicitly encoding the VDB's adaptive structure [S1][S2, unofficial]. It builds on [OpenVDB (VDB)](1508-openvdb-vdb.md) by leveraging its hierarchical structure to mask out regions outside the active voxel set, preventing the network from extrapolating into untrained background areas [S1][S2, unofficial].

## How it works
**Inputs:**
1. An existing VDB grid (OpenVDB or NanoVDB) containing value regression data [S1][S2, unofficial].
2. A value regression MLP architecture [S1][S2, unofficial].
3. Training hyperparameters including epochs, batch size, and optimizer settings [S3].

**Outputs:**
1. A trained MLP that approximates the values within the active voxel regions of the input VDB grid [S1][S2, unofficial].
2. Implicit encoding of the VDB's adaptive sparse structure into the network's weights [S1][S2, unofficial].

**Data Structures:**
*   **VDB Grid:** The source structure, typically OpenVDB or NanoVDB, containing active and inactive voxels [S1][S2, unofficial].
*   **Active Voxels:** A subset of voxels defined by the VDB's internal state, such as a narrow-band level set [S1][S2, unofficial].
*   **NeuralVDB Data:** A data structure that embeds the hierarchical structure from the source VDB (excluding dense leaf nodes) to mask out random access outside active voxel regions [S1][S2, unofficial].

**Steps:**
1.  **Initialization:** Start with an existing VDB grid, either represented as OpenVDB or NanoVDB [S1][S2, unofficial].
2.  **Active Voxel Definition:** Define the set of active voxels. For a narrow-band level set (truncated signed distance field), active voxels "uniformly sandwich" the zero-crossing surface [S1][S2, unofficial]. Specifically, for a narrow-band level set of width six, active voxels are in the range $[-3\Delta, 3\Delta]$ where $\Delta$ denotes the voxel size [S1][S2, unofficial]. For other volumes like fog (normalized density), the active set is wider but still bounded with non-trivial boundaries [S1][S2, unofficial].
3.  **Sampling:** For each training epoch (pass over the training set), randomly sample the active voxels from the VDB tree [S1][S2, unofficial].
4.  **Exclusion:** Explicitly exclude all inactive values (e.g., background values) encoded in the VDB tree from the training batch [S1][S2, unofficial].
5.  **Training:** Train the value regression MLP using only the sampled active voxels [S1][S2, unofficial]. This allows the model to focus its learning capacity on the most important content encoded into the VDB tree [S1][S2, unofficial].
6.  **Masking:** Embed the hierarchical structure from the source VDB as part of the NeuralVDB data (except dense leaf nodes) to mask out any random access outside the active voxel regions which are not trained [S1][S2, unofficial]. This prevents the network from extrapolating well outside the active voxels, which is by-design [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_field_training(vdb_grid, mlp, epochs, batch_size, optimizer):
    # Step 6: Prepare masking structure from VDB hierarchy
    # Embed hierarchical structure from source VDB (excluding dense leaf nodes)
    # to mask out random access outside active voxel regions.
    masking_structure = []
    for node in vdb_grid.traverse():
        if not node.is_dense_leaf():
            masking_structure.append(node)

    for epoch in range(epochs):
        # Step 2: Identify active voxels based on VDB state
        # For narrow-band level set of width 6: active in [-3*dx, 3*dx]
        active_indices = []
        for node in vdb_grid.traverse():
            for voxel in node.voxels:
                if voxel.is_active():
                    active_indices.append(voxel.index)

        # Step 3: Randomly sample active voxels
        batch_indices = random.sample(active_indices, min(batch_size, len(active_indices)))

        # Step 4: Exclude inactive values (implicitly handled by sampling only active)
        # Retrieve coordinates and ground truth values for sampled active voxels
        coordinates = []
        targets = []
        for idx in batch_indices:
            coord = vdb_grid.index_to_world(idx)
            val = vdb_grid.get_value(idx)
            coordinates.append(coord)
            targets.append(val)

        # Step 5: Train MLP on sampled active voxels
        # Forward pass
        predictions = mlp.forward(coordinates)

        # Compute loss against ground truth
        loss = sum((p - t)**2 for p, t in zip(predictions, targets)) / len(targets)

        # Backward pass and optimization
        optimizer.step(mlp, loss)

    return mlp
```

**Parameters:**
*   **Narrow-band width:** For a narrow-band level set, the width determines the range of active voxels. A width of six implies active voxels in the range $[-3\Delta, 3\Delta]$ [S1][S2, unofficial].
*   **Voxel size ($\Delta$):** The size of a single voxel in the grid [S1][S2, unofficial].
*   **Batch size:** Number of active voxels sampled per training step [S3].
*   **Learning rate:** Used in optimization (e.g., Adam optimizer) [S3]. Typical value: $5 \times 10^{-4}$ [S3].
*   **Epochs:** Number of passes over the training set [S3]. Typical value: 120 epochs [S3].

**Edge Cases and Pitfalls:**
*   **Extrapolation:** The network will not extrapolate well outside the active voxels [S1][S2, unofficial]. This is by-design [S1][S2, unofficial]. To handle this, the hierarchical structure from the source VDB is embedded as part of the NeuralVDB data (except dense leaf nodes) to mask out any random access outside the active voxel regions which are not trained [S1][S2, unofficial].
*   **Dense Leaf Nodes:** Dense leaf nodes in the VDB hierarchy are excluded from the masking structure [S1][S2, unofficial].
*   **Sparsity vs. Density:** Although tree nodes are dense, the training introduces sparseness by only sampling active voxels [S1][S2, unofficial].

## Subtopics

### [PlenVDB Training](24468-plenvdb-training.md)
PlenVDB Training is a sparse field training strategy that replaces the dense voxel grid of DVGO with an OpenVDB structure to represent radiance fields, enabling memory-efficient optimization and rendering. It distinguishes itself from dense-grid methods by explicitly managing sparsity through voxel inactivation during fine training, while maintaining the coarse-to-fine optimization pipeline and trilinear interpolation capabilities of its predecessors.

### Hybrid Sparse Voxel Sampling Strategy
A strategy to select a sparse voxel set for ground-truth supervision by combining gradient magnitude analysis and random sampling [S3]. It selects 60% of voxels from high gradient magnitude regions and the remaining 40% randomly sampled across the volume [S3]. At each iteration, a new set of voxel samples is selected for reconstruction loss computation against the dense volume [S3]. This approach aims to keep the total memory footprint of the Gaussian representations within 25% of the original volumetric data size [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method introduces sparseness in training despite the fact that tree nodes are dense [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources. The approach relies on the existing VDB grid structure and the MLP weights [S1][S2, unofficial].
*   **Measured Performance:** Not given in the sources for the general Sparse Field Training method [S1][S2, unofficial]. The Hybrid Sparse Voxel Sampling Strategy reduces memory footprint to 25% of the original volumetric data size [S3].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Focuses learning capacity on significant content; implicitly encodes VDB's adaptive structure; provides a simple but efficient way to introduce sparseness in training [S1][S2, unofficial].
*   **Limitations:** Does not extrapolate well outside active voxels; requires an initial VDB grid; performance depends on the quality of the active voxel definition [S1][S2, unofficial].
*   **When to use:** When dealing with sparse volumetric data where background values are unimportant or known (e.g., narrow-band level sets, fog volumes) [S1][S2, unofficial].
*   **When not to use:** When the volume is dense or when extrapolation into background regions is required [S1][S2, unofficial].

## Background
Sparse Field Training was introduced in the NeuralVDB paper [S1][S2, unofficial]. The method leverages the existing VDB infrastructure to manage sparsity during the training of value regression MLPs [S1][S2, unofficial].

## Sources
[S1] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks, https://www.emergentmind.com/papers/2208.04448, fetched 2026-10-27
[S2] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks | NVIDIA, https://www.youtube.com/watch?v=IfgeduMv_ns, fetched 2026-11-04 (unofficial)
[S3] Gaussian Volumetric Representation for Efficient Shear-Warp Visualization, https://doi.org/10.1007/978-3-032-37461-5_35, fetched 2026-10-26
