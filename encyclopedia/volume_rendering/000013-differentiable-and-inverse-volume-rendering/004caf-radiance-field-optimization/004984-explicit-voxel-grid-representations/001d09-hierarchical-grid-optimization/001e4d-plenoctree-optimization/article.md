# PlenOctree Optimization

Also called: Fourier PlenOctree Fine-tuning, Fourier PlenOctree Optimization, Structure Refinement (Octree Optimization)

## Overview
PlenOctree Optimization is a post-processing stage that refines a pre-constructed sparse octree representation of a radiance field by optimizing its voxel parameters against training images [S1, unofficial][S3]. It solves the problem of reconstruction artifacts and blurring that remain after the initial conversion from a neural network (such as a NeRF-SH model) to an explicit grid [S1, unofficial][S3]. Unlike [PlenOctree Conversion](1359-plenoctree-conversion.md), which constructs the initial sparse structure, this method improves image quality by back-propagating gradients through the differentiable rendering pipeline using the standard NeRF loss [S1, unofficial] or the differentiable DFT mapping for Fourier variants [S3]. It differs from [PlenOctree Fine-tuning](1465-plenoctree-fine-tuning.md) by explicitly handling structure refinement and dynamic scene optimization in certain implementations [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A converted PlenOctree structure with fixed topology containing density $\sigma$ and spherical harmonics (SH) coefficients for color $\mathbf{c}$ at each leaf node; a set of training images $I_{it}$ for views $i$ and frames $t$; camera poses [S1, unofficial][S3].
*   **Output:** Optimized density and SH coefficients for the leaf nodes [S1, unofficial].

**Data Structures:**
The PlenOctree is a hierarchical grid. Each leaf node stores:
1.  Density $\sigma$ (scalar) [S1, unofficial].
2.  SH coefficients for RGB channels (vectors) [S1, unofficial].

**Parameters:**
*   **Learning Rate:** $1 \times 10^7$ for NeRF-synthetic; $1.5 \times 10^6$ for Tanks&Temples [S1, unofficial].
*   **Epochs:** Maximum 80 for NeRF-synthetic; 40 for Tanks&Temples [S1, unofficial].
*   **Precision:** Float32 for optimization stability; Float16 for storage [S1, unofficial].
*   **Leaf Node Budget:** In structure refinement variants, a maximum number of leaf nodes (e.g., 1024) [S2].
*   **Initial Resolution:** In structure refinement variants, initialized to $4^3 = 64$ [S2].
*   **Validation Split:** 10% of the training set for Tanks&Temples [S1, unofficial].

**Step-by-Step Method:**
1.  **Initialization:** Load the converted PlenOctree. If performing structure refinement, initialize with a uniform grid of resolution $4^3=64$ [S2].
2.  **Forward Rendering:** For each training view, render the image $\hat{I}$ by tracing rays through the octree, sampling density and color from the leaf nodes, and evaluating the SH basis functions with the view direction [G].
3.  **Loss Computation:** Calculate the loss between the rendered image $\hat{I}_{it}$ and the ground truth $I_{it}$.
    *   Standard PlenOctree Loss: Mean Squared Error (MSE) on RGB channels [S1, unofficial].
    $$ L = \sum_{r \in R} \| C(r) - \hat{C}(r) \|_2^2 $$
    where $R$ is the set of rays, $C(r)$ is the ground truth color, and $\hat{C}(r)$ is the rendered color [S1, unofficial].
    *   Fourier PlenOctree Loss (Dynamic): Sum of squared L2 norms over $T$ frames and $N$ views [S3].
    $$ L = \sum_{t=1}^{T} \sum_{i=1}^{N} \| \hat{I}_{it} - I_{it} \|_2^2 $$
4.  **Gradient Propagation:** Compute gradients of the loss with respect to the leaf node parameters ($\sigma$ and SH coefficients). Standard PlenOctrees use analytic derivatives of the piecewise constant volume rendering equation [S1, unofficial]. Fourier PlenOctrees back-propagate through the differentiable DFT mapping function [S3].
5.  **Parameter Update:** Update the leaf node parameters using Stochastic Gradient Descent (SGD) [S1, unofficial].
6.  **Structure Refinement (Optional/Variant):** If using structure refinement [S2]:
    *   Wait for training to converge on the current resolution [S2].
    *   Compute per-node error [S2].
    *   Apply splitting or merging: split nodes if the resulting number of leaves does not exceed the budget, otherwise merge low-error nodes to allow splitting of high-error leaves [S2].
    *   Repeat until convergence or max steps [S2].
7.  **Early Stopping:** Monitor PSNR on a validation set and stop if no improvement is observed [S1, unofficial].
8.  **Storage:** Convert optimized parameters to Float16 for storage [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Optimization must run in Float32 for stability; downgrading to Float16 before optimization causes divergence [S1, unofficial].
*   **Boundary Conditions:** Empty space culling is typically applied during conversion but may be disabled during structure refinement demonstrations to show adaptive node allocation [S2].
*   **Degenerate Input:** If the initial conversion produces a grid where all voxels fall below the weight threshold $\tau_w$, the octree will be empty and optimization will fail [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plenoctree_optimization(plenoctree, training_data, config):
    # Split validation set if specified
    val_data = None
    if config.validation_split > 0.0:
        n_val = int(len(training_data) * config.validation_split)
        val_data = training_data[-n_val:]
        training_data = training_data[:-n_val]
        
    best_psnr = -1.0
    patience_counter = 0
    
    for epoch in range(config.max_epochs):
        import random
        random.shuffle(training_data)
        
        for image, pose in training_data:
            # Forward pass: render image from current PlenOctree
            # Trace rays through octree, sample sigma and SH coefficients from leaves
            # Evaluate SH basis functions with view direction to compute color c
            # Integrate using volume rendering equation
            rendered_image = render_plenoctree(plenoctree, pose)
            
            # Compute Loss (MSE)
            loss = sum((r - g) ** 2 for r, g in zip(rendered_image, image)) / len(rendered_image)
            
            # Backward pass: compute gradients w.r.t leaf parameters
            # Standard PlenOctree uses analytic derivatives of volume rendering [S1, unofficial]
            # Fourier PlenOctree backpropagates through DFT mapping [S3]
            gradients = compute_gradients(loss, plenoctree.leaf_nodes)
            
            # Update parameters using SGD
            for p, g in zip(plenoctree.leaf_nodes.parameters, gradients):
                p -= config.learning_rate * g
                
        # Validation and Early Stopping
        if val_data:
            current_psnr = compute_psnr(plenoctree, val_data)
            if current_psnr > best_psnr:
                best_psnr = current_psnr
                patience_counter = 0
                save_checkpoint(plenoctree)
            else:
                patience_counter += 1
                if patience_counter >= config.early_stopping_patience:
                    break
                    
        # Structure Refinement (if applicable) [S2]
        if config.structure_refinement and epoch % config.refinement_interval == 0:
            errors = compute_per_node_error(plenoctree)
            current_leaves = len(plenoctree.leaves)
            
            if current_leaves < config.max_leaf_nodes:
                # Sort leaves by error descending to split highest error nodes first
                sorted_leaves = sorted(plenoctree.leaves, key=lambda leaf: errors[leaf], reverse=True)
                nodes_to_split = sorted_leaves[:config.max_leaf_nodes - current_leaves]
                for node in nodes_to_split:
                    split_node(node)
            else:
                # Sort leaves by error ascending to merge lowest error nodes first
                sorted_leaves = sorted(plenoctree.leaves, key=lambda leaf: errors[leaf])
                nodes_to_merge = sorted_leaves[:current_leaves - config.max_leaf_nodes]
                for node in nodes_to_merge:
                    merge_node(node)
                
    # Final Storage Conversion
    plenoctree.convert_to_float16()
    return plenoctree

# Helper functions (standard operations or source-specific logic)
def render_plenoctree(plenoctree, pose):
    # Not given in the sources. Standard volume rendering along rays.
    pass
def compute_gradients(loss, leaf_nodes):
    # Not given in the sources. Analytic derivatives or DFT backprop.
    pass
def compute_psnr(plenoctree, val_data):
    # Not given in the sources. Standard PSNR calculation.
    pass
def compute_per_node_error(plenoctree):
    # Not given in the sources. Computes per-node error as defined in Eq. 9 of [S2].
    pass
def save_checkpoint(plenoctree):
    # Not given in the sources. Standard checkpointing.
    pass
def split_node(node):
    # Not given in the sources. Splits a leaf into children.
    pass
def merge_node(node):
    # Not given in the sources. Merges a node with its siblings.
    pass
```

## Subtopics

### [PlenOctree Conversion](1359-plenoctree-conversion.md)
Constructs the initial sparse octree from a trained NeRF-SH model. Choose this when starting from a neural field representation.

### [Analytic Derivatives of PlenOctree Rendering](1360-analytic-derivatives-of-plenoctree-rendering.md)
Provides the gradient computation for the volume rendering equation with respect to density and color. Choose this for efficient back-propagation in standard PlenOctrees.

### [PlenOctree Fine-tuning](1465-plenoctree-fine-tuning.md)
General fine-tuning process to accelerate rendering and improve quality. Choose this for general quality improvement after conversion.

## Operating characteristics
*   **Time Complexity:** Significantly faster than training implicit NeRFs. PlenOctree optimization operates at ~3 million rays per second, compared to ~9,000 rays per second for NeRF training [S1, unofficial]. Total optimization time is around 10 minutes per scene on a single NVIDIA V100 GPU [S1, unofficial]. For dynamic Fourier PlenOctrees, total reconstruction time is ~2 hours for 60 views and 60 frames on an RTX 3090 [S3].
*   **Memory Complexity:** Depends on the number of leaf nodes. The structure is sparse, but intermediate memory during training can be high if all feature volumes are decoded [S2]. Storage is reduced by using Float16 [S1, unofficial].
*   **Strengths:** Real-time rendering capability (3500x faster than NeRF [S1, unofficial]); high image quality comparable to NeRF [S1, unofficial]; efficient optimization due to explicit representation [S1, unofficial][S3].
*   **Limitations:** Requires a pre-trained NeRF-SH model [S1, unofficial].
*   **When to use:** When real-time rendering of a radiance field is required and a pre-trained NeRF is available [S1, unofficial].
*   **When not to use:** When training from scratch without a neural field prior [G].

## Background
PlenOctree Optimization was introduced alongside the PlenOctrees method by Yu et al. [S1, unofficial]. It addresses the need for real-time rendering of Neural Radiance Fields (NeRFs) by converting them into a sparse octree structure and then refining it [S1, unofficial]. The method leverages the differentiability of the volume rendering equation and, in the case of Fourier PlenOctrees, the DFT mapping [S3]. Structure refinement techniques, such as those in NeAT [S2], have been adapted to optimize octree topology during training.

## Sources
[S1] PlenOctrees For Real-time Rendering of Neural Radiance Fields (NeRFs), http://alexyu.net/plenoctrees/, fetched 2026-10-28 (unofficial)
[S2] NeAT: Neural Adaptive Tomography, https://doi.org/10.48550/arxiv.2202.02171, fetched 2026-10-26
[S3] Fourier PlenOctrees for Dynamic Radiance Field Rendering in Real-time, https://doi.org/10.1109/cvpr52688.2022.01316, fetched 2026-10-26
