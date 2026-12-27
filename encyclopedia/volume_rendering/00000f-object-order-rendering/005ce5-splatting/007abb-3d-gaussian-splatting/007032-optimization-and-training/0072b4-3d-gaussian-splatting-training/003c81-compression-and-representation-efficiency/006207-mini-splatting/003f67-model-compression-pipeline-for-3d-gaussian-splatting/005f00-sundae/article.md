# SUNDAE

Also called: Spectrally Pruned Gaussian Fields with Neural Compensation
## Overview
SUNDAE is a graph-based compression method for 3D Gaussian Splatting that reduces computational load by pruning redundant Gaussians while preserving key scene details [S1, S2]. It distinguishes itself from direct splatting by shifting to feature splatting, utilizing a neural compensation head to interpolate features and recover fine details lost during pruning [S1, S2].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\{G_i\}$ with attributes (position, covariance, opacity, spherical harmonics coefficients, color) [G].
*   **Output:** A pruned subset of Gaussians and a trained neural network model for feature reconstruction [S1, S2].

**Data Structures:**
*   **Gaussian Graph:** Nodes represent Gaussians, and edges encode spatial relationships or proximity between them [S2].
*   **Neural Compensation Head:** A lightweight convolutional neural network (CNN) used for feature interpolation [S1, S2].

**Steps:**
1.  **Graph Construction:** Construct a graph where nodes are the 3D Gaussians and edges capture their spatial relationships [S2].
2.  **Spectral Pruning:** Apply a band-limited graph filter to the constructed graph to selectively down-sample (prune) the Gaussians, removing redundant ones while preserving key scene details [S2].
3.  **Feature Splatting Setup:** Shift from direct Gaussian attribute rendering to feature splatting, where the pruned Gaussians carry reduced or interpolated features [S1].
4.  **Neural Compensation:** Employ the lightweight neural network-based feature interpolation head to recover fine details potentially lost during the pruning process, compensating for information loss from down-sampling [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sundae_compress(gaussians):
    """
    Compress 3D Gaussians using SUNDAE.
    Args:
        gaussians: List of Gaussian objects with position, covariance, opacity, SH, color.
    Returns:
        pruned_gaussians: Subset of input Gaussians.
        neural_head: Trained CNN for feature interpolation.
    """
    # Step 1: Construct graph based on spatial relationships [S2]
    # Sources do not specify the exact graph construction algorithm or edge metric.
    graph = build_graph(gaussians)
    
    # Step 2: Apply band-limited graph filter to prune [S2]
    # Sources do not specify the filter cutoff frequency or down-sampling selection logic.
    pruned_gaussians = apply_bandlimited_graph_filter(graph, gaussians)
    
    # Step 3: Train neural compensation head [S1, S2]
    # The head interpolates features to recover lost details.
    # Training minimizes reconstruction error between original and pruned+compensated rendering.
    # Sources do not specify the CNN architecture or optimization procedure.
    neural_head = train_cnn_head(pruned_gaussians, gaussians)
    
    return pruned_gaussians, neural_head

def build_graph(gaussians):
    # [S2] Graph construction step. Sources do not specify edge creation metric.
    pass

def apply_bandlimited_graph_filter(graph, gaussians):
    # [S2] Spectral pruning step. Sources do not specify filter cutoff or selection algorithm.
    pass

def train_cnn_head(pruned_gaussians, original_gaussians):
    # [S1, S2] Neural compensation step. Sources do not specify CNN architecture or loss function.
    pass
```

**Parameters:**
*   **Band-limited graph filter cutoff:** Not given in the sources [G].
*   **Neural network architecture:** Lightweight CNN [S1, S2]. Specific layers or dimensions are not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Information Loss:** Pruning may remove critical details; the neural compensation head is designed to counteract this [S2].
*   **Graph Construction:** The method relies on capturing spatial relationships; the specific metric for edge creation is not defined in the sources [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Reduces memory usage by pruning Gaussians and using a lightweight neural network for compensation [S1, S2].
*   **Performance:** The method aims to balance efficient Gaussian placement with the preservation of visual quality [S2].
*   **Strengths:** Preserves key scene details while reducing redundancy; shifts to feature splatting for potentially more efficient representation [S1, S2].
*   **Limitations:** Requires training and storing a neural network for compensation [S1, S2].
*   **When to use:** When hardware-oriented deployment requires reduced computational complexity and memory usage for 3DGS [S1].

## Background
SUNDAE (Spectrally Pruned Gaussian Fields with Neural Compensation) is a graph-based compression method for 3D Gaussian Splatting [S1, S2]. It was introduced to push contextual modeling in 3DGS to a finer granularity [S1]. The method is cited as reference [39] in [S1] and [54] in [S2].
## Sources
[S1] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
