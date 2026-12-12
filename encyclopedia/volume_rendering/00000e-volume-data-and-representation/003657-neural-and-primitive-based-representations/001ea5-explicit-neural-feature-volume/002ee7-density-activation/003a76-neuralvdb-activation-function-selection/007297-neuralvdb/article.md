# NeuralVDB

Also called: Neural VDB, VBA

## Overview
NeuralVDB is a hybrid data structure that replaces the lower nodes of a shallow, wide VDB tree with hierarchical neural networks to encode topology and value information, significantly reducing memory footprints while maintaining spatial adaptivity [S1]. Unlike statistical approaches like PCA or auto-encoders, NeuralVDB deliberately "over-fits" to the input volume to memorize it, trading off statistical generalization for the flexibility to handle arbitrary sparse inputs [S1]. It offers an order of magnitude higher compression ratio than NanoVDB and two orders of magnitude higher than OpenVDB for in-core representations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse volumetric dataset (e.g., Signed Distance Fields, density volumes, vector fields) represented in a standard VDB tree structure [S1].
*   **Output:** A compressed representation consisting of the upper VDB tree structure and a set of trained Multi-Layer Perceptrons (MLPs) [S1].

**Data Structures:**
1.  **VDB Tree Structure:** NeuralVDB retains the standard VDB tree structure for the upper levels [S1]. The default configuration is a four-level tree with high fanout factors: $32^3$ nodes at the top level, $16^3$ at the second level, and $8^3$ at the third level [S1]. This covers coordinate domains of $4096^3$, $128^3$, and $8^3$ respectively [S1].
2.  **Neural Networks:** Multiple MLPs partition the entire coordinate span of the sparse volume into partially overlapping domains [S1]. Each MLP maps floating-point voxel coordinates $(x, y, z)$ to the relevant value type of the VDB tree [S1].
    *   **Regression MLPs:** Used for scalar and vector values [S1].
    *   **Classifier MLPs:** Used for binary masks indicating whether a coordinate maps to an active value or child node (topology) [S1].
3.  **Optimized Versions:**
    *   `[Hash, 5, 4, NN(3)]`: Applies neural networks only to leaf nodes, favoring fast random access [S1].
    *   `[Hash, 5, NN(4), NN(3)]`: Applies neural networks heuristically to the two lower levels, achieving a smaller memory footprint at the cost of slower access [S1].

**Training and Optimization:**
The networks are trained to minimize reconstruction error [S1]. For regression tasks (scalar/vector values), the loss function is Mean Squared Error (MSE) [S1]:

$$L_{\text{MSE}}(f, \hat{f}) = \frac{1}{N} \sum_{i=1}^N (f - \hat{f}_i)^2 \quad (1)$$

where $f$ is the target value and $\hat{f}_i$ is the predicted value from the network [S1]. For Signed Distance Field (SDF) data, the target values are scaled to the range $[-1, 1]$ [S1]. For fog/density volumes, the original range, typically $[0, 1]$, is preserved [S1]. For classification tasks (binary masks), a classifier network is used to encode topology [S1]. NeuralVDB is an open framework that does not require a dedicated network architecture, allowing any purely neural or hybrid methods to be used as black-box submodules [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def train_neural_vdb(vdb_tree, target_values, target_masks, learning_rate=0.001, epochs=1000):
    """
    Trains hierarchical MLPs to replace lower VDB nodes.
    Args:
        vdb_tree: Retained upper-level VDB tree structure.
        target_values: Dict mapping (x,y,z) to scalar/vector targets.
        target_masks: Dict mapping (x,y,z) to binary active states.
        learning_rate: Optimization step size.
        epochs: Training iterations.
    Returns:
        reg_weights: Trained regression MLP weights.
        clf_weights: Trained classifier MLP weights.
    """
    # [G] Initialize MLP weights with small random values
    reg_weights = [random.uniform(-0.1, 0.1) for _ in range(10)]
    clf_weights = [random.uniform(-0.1, 0.1) for _ in range(10)]
    
    # [G] Partition coordinate span into partially overlapping domains
    # and sample coordinates from the sparse volume
    coords = list(set(list(target_values.keys()) + list(target_masks.keys())))
    
    for epoch in range(epochs):
        reg_grads = [0.0] * len(reg_weights)
        clf_grads = [0.0] * len(clf_weights)
        
        for coord in coords:
            x, y, z = coord
            # Regression forward pass
            pred_val = sum(w * c for w, c in zip(reg_weights, [x, y, z, 1.0]))
            target_val = target_values.get(coord, 0.0)
            
            # Scale target for SDF data
            if min(target_values.values()) < -1.0:
                target_val = max(-1.0, min(1.0, target_val))
                
            # MSE loss accumulation
            error = target_val - pred_val
            for i in range(len(reg_weights)):
                reg_grads[i] += error * [x, y, z, 1.0][i]
                
            # Classification forward pass
            mask_logit = sum(w * c for w, c in zip(clf_weights, [x, y, z, 1.0]))
            pred_mask = 1.0 / (1.0 + math.exp(-mask_logit))
            target_mask = target_masks.get(coord, 0.0)
            
            # Binary cross-entropy gradient (standard operation)
            clf_grad = pred_mask - target_mask
            for i in range(len(clf_weights)):
                clf_grads[i] += clf_grad * [x, y, z, 1.0][i]
                
        # Update weights
        for i in range(len(reg_weights)):
            reg_weights[i] -= learning_rate * reg_grads[i]
        for i in range(len(clf_weights)):
            clf_weights[i] -= learning_rate * clf_grads[i]
            
    return reg_weights, clf_weights

def query_neural_vdb(reg_weights, clf_weights, coord):
    """
    Retrieves value and topology status for a given coordinate.
    Args:
        reg_weights: Trained regression MLP weights.
        clf_weights: Trained classifier MLP weights.
        coord: Tuple (x, y, z).
    Returns:
        value: Predicted scalar/vector value.
        is_active: Boolean indicating if the node/voxel is active.
    """
    x, y, z = coord
    # Query topology
    mask_logit = sum(w * c for w, c in zip(clf_weights, [x, y, z, 1.0]))
    is_active = 1.0 / (1.0 + math.exp(-mask_logit)) > 0.5
    
    # Query value if active
    value = None
    if is_active:
        value = sum(w * c for w, c in zip(reg_weights, [x, y, z, 1.0]))
        
    return value, is_active

def compress_vdb(vdb_tree, reg_weights, clf_weights):
    """
    Saves the compressed NeuralVDB representation.
    Args:
        vdb_tree: Retained upper-level VDB tree.
        reg_weights: Trained regression network weights.
        clf_weights: Trained classifier network weights.
    Returns:
        file_data: Binary data containing tree structure and network weights.
    """
    # [G] Serialize tree structure and network weights to binary format
    tree_data = str(vdb_tree).encode()
    weights_data = str(reg_weights + clf_weights).encode()
    return tree_data + weights_data
```

**Parameters:**
*   **VDB Tree Depth:** Typically four levels [S1].
*   **Fanout Factors:** $32^3$ (top), $16^3$ (second), $8^3$ (third) [S1].
*   **Network Architecture:** Not fixed; NeuralVDB is an open framework allowing any purely neural or hybrid methods as black-box submodules [S1].
*   **Optimization Target:** For standard NeuralVDB, the focus is on minimizing MSE for values [S1]. In related applications like VBA, simultaneous optimization of camera poses, grid features, and MLP parameters is performed [S2].

**Edge Cases and Pitfalls:**
*   **Precision:** NeuralVDB incurs small, user-controlled compression errors [S1].
*   **Temporal Coherency:** For animated volumes, temporal encoding is used for warm-starting training and improving temporal coherency [S1].
*   **Access Speed:** The version `[Hash, 5, 4, NN(3)]` favors fast random access, whereas `[Hash, 5, NN(4), NN(3)]` achieves a smaller memory footprint at the cost of slower access [S1].

## Operating characteristics
*   **Compression Ratio:**
    *   Disney Cloud dataset: 25 MB (NeuralVDB) vs. 1.5 GB (OpenVDB, 16-bit quantization, Blosc), a reduction factor of 60 [S1].
    *   Space ship breaching simulation: 1.2 MB (NeuralVDB) vs. 22.7 GB (OpenVDB, 16-bit, Blosc), a reduction factor of 18 [S1].
    *   General sparse signed distance fields and density volumes: Compression ratios from 10x to more than 100x from already compressed VDB inputs [S1].
*   **Comparison:**
    *   Offers an order of magnitude higher compression ratio than NanoVDB [S1].
    *   Offers two orders of magnitude higher compression ratio than OpenVDB for in-core representations [S1].
    *   NanoVDB rarely exceeds 6x compression when low quantization noise is desired [S1].
*   **Memory Footprint:** Reduces memory footprints by orders of magnitude [S1].
*   **Speed:** Sacrifices rendering speed for compression efficiency, as improving rendering speed is explicitly a non-goal of NeuralVDB [S1]. The `[Hash, 5, 4, NN(3)]` version favors fast random access, while `[Hash, 5, NN(4), NN(3)]` is slower [S1].
*   **Compatibility:** Compatible with existing VDB pipelines; supports both out-of-core decompression (offline compression codec) and in-core decompression (online applications like rendering) [S1].
*   **Limitations:** Not designed for dense domain compression like JPEG/MPEG; specifically targets inherently sparse 3D data [S1].

## Background
*   **Origin:** Introduced in 2022 [S1].
*   **Development:** Builds upon the VDB data structure introduced by Museth in 2013 [S1]. It leverages advancements in machine learning, specifically neural networks, to compress sparse volumetric data [S1].
*   **Usage:** Used for static sparse volumes and animated volumes [S1]. It is designed to be compatible with industry standards like OpenVDB and NanoVDB [S1].
*   **Related Work:** Contrasted with Neural Geometric Level of Detail (NGLOD), Variable Bitrate Neural Fields (VBNeRF), and Instant Neural Graphics Primitives (Instant NGP) [S1]. It also relates to VBA, which uses a B+ tree combined with VDB grids for NeRF optimization [S2].

## Sources
[S1] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks, https://www.emergentmind.com/papers/2208.04448, fetched 2026-10-27
[S2] Advancement in Neural Radiance Fields Propulsion for SLAM: A Novel Upgrade, https://www.atlantis-press.com/proceedings/icaic-24/126003439, fetched 2026-10-28
