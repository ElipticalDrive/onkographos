# Neural Network Pruning for NeRF

Also called: Global Pruning, Magnitude Pruning, Model Pruning, Neural Network Pruning for 3D Scene Compression

## Overview
This method compresses a Neural Radiance Field (NeRF) by removing weights with the smallest magnitudes from the fully-connected neural network representing the scene, thereby reducing storage size and inference time [S1, unofficial]. Unlike traditional 3D compression which stores and compresses redundant 2D images, this approach compresses the functional representation directly, avoiding the inefficiency of decoding multiple images before rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model, defined as a fully-connected neural network (MLP) that maps a 5D coordinate $(x, y, z, \theta, \phi)$ to volume density $\sigma$ and view-dependent emitted radiance $c$ [S1, unofficial].
*   **Output:** A pruned NeRF model with reduced weight count and a retrained version of the pruned model [S1, unofficial].

**Data Structures:**
The NeRF model consists of fully-connected layers [S1, unofficial].

**Numbered Steps:**
1.  **Collect Weights:** Gather all weights from the fully-connected layers of the NeRF model [S1, unofficial].
2.  **Calculate Threshold:** Sort all weights $w$ in the network by absolute magnitude $|w|$. Select the threshold $\tau$ such that the bottom $p$ percent of weights are below $\tau$ [S1, unofficial].
3.  **Apply Mask:** Create a binary mask where weights are kept if $|W_{ij}| \ge \tau$ and removed otherwise. Update the weights by zeroing out the pruned entries [S1, unofficial].
4.  **Retrain:** Perform optimization for 500 iterations using the original NeRF hyperparameters [S1, unofficial].

**Formulas:**
*   **Pruning Threshold:** $\tau$ is the value at index $\lfloor N \cdot p \rfloor$ in the sorted list of absolute weights, where $N$ is the total number of weights and $p$ is the pruning ratio [S1, unofficial].
*   **Compression Factor:** $C = \frac{1}{1-p}$, where $p$ is the fraction of weights removed [S1, unofficial].

**Parameters:**
*   **Pruning Ratio ($p$):** The fraction of weights to remove. Typical values used in experiments are 30%, 50%, 70%, and 90% [S1, unofficial].
*   **Pruning Strategy:** Global magnitude pruning. A single threshold $\tau$ is calculated across all layers of the network [S1, unofficial]. Weights with absolute magnitude $|w| < \tau$ are removed [S1, unofficial].
*   **Retraining Duration:** 500 iterations [S1, unofficial].
*   **Retraining Hyperparameters:** Identical to the hyperparameters of the corresponding iterations in the original NeRF paper [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Artifacts without Retraining:** Pruning without retraining causes visible artifacts in geometry and coloring starting at 50% pruning ratio, with disturbing quality degradation at 70% and severe artifacts at 90% [S1, unofficial].
*   **Retraining Limitations:** Retraining fixes most artifacts, but quality remains significantly degraded at 90% pruning ratio [S1, unofficial].
*   **Global vs. Structured:** Global pruning is chosen over structured pruning for flexibility in adjusting sparsity across different layers, yielding a better performance-compression trade-off [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def prune_and_retrain(weights, pruning_ratio, retrain_iterations=500):
    # 1. Collect all weights (assumed to be a flat list of floats)
    # 2. Calculate global threshold
    sorted_weights = sorted(weights)
    threshold_index = int(len(sorted_weights) * pruning_ratio)
    threshold = sorted_weights[threshold_index] if threshold_index < len(sorted_weights) else 0.0
    
    # 3. Apply pruning mask
    pruned_weights = [w if abs(w) >= threshold else 0.0 for w in weights]
    
    # 4. Retrain
    # The sources do not specify the exact training loop or loss function, only that retraining runs for 500 iterations with the original NeRF hyperparameters [S1, unofficial].
    return pruned_weights
```

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** The storage size is reduced by a factor of $1/(1-p)$, where $p$ is the pruning ratio. For example, 90% pruning yields a compression factor of $\times 10.00$ [S1, unofficial].
*   **Inference Time:** Pruning speeds up inference compared to other neural network compression approaches, providing faster rendering [S1, unofficial].

**Measured Performance:**
*   **Fern Dataset [S1, unofficial]:**
    *   Original: PSNR 24.73, MSE 0.0066, Compression $\times 1.00$.
    *   30% Pruned: PSNR 25.41, MSE 0.0067, Compression $\times 1.43$.
    *   30% Retrained: PSNR 25.45, MSE 0.0062, Compression $\times 1.43$.
    *   50% Pruned: PSNR 22.48, MSE 0.0116, Compression $\times 2.00$.
    *   50% Retrained: PSNR 24.78, MSE 0.0071, Compression $\times 2.00$.
    *   70% Pruned: PSNR 20.97, MSE 0.0165, Compression $\times 3.33$.
    *   70% Retrained: PSNR 22.51, MSE 0.0134, Compression $\times 3.33$.
    *   90% Pruned: PSNR 16.87, MSE 0.0706, Compression $\times 10.00$.
    *   90% Retrained: PSNR 20.25, MSE 0.0318, Compression $\times 10.00$.
*   **Lego Dataset [S1, unofficial]:**
    *   Original: PSNR 31.70, MSE 0.0028, Compression $\times 1.00$.
    *   30% Pruned: PSNR 29.14, MSE 0.0034, Compression $\times 1.43$.
    *   30% Retrained: PSNR 30.43, MSE 0.0029, Compression $\times 1.43$.
    *   50% Pruned: PSNR 25.32, MSE 0.0077, Compression $\times 2.00$.
    *   50% Retrained: PSNR 26.97, MSE 0.0051, Compression $\times 2.00$.
    *   70% Pruned: PSNR 21.70, MSE 0.0144, Compression $\times 3.33$.
    *   70% Retrained: PSNR 25.26, MSE 0.0085, Compression $\times 3.33$.
    *   90% Pruned: PSNR 15.99, MSE 0.0786, Compression $\times 10.00$.
    *   90% Retrained: PSNR 20.42, MSE 0.0352, Compression $\times 10.00$.

**Strengths and Limitations:**
*   **Strengths:** Intuitive implementation; speeds up inference; avoids redundancy of storing 2D images [S1, unofficial].
*   **Limitations:** High pruning ratios (e.g., 90%) lead to severe quality loss even after retraining; requires retraining to mitigate artifacts [S1, unofficial].

**When to Use:**
Use this method when storage size and inference speed are critical constraints for a NeRF application, and moderate compression ratios (30-70%) are acceptable. Avoid for very high compression ratios (>90%) due to significant quality degradation [S1, unofficial].

## Background
This method was introduced in a 2021 project by Stanford CS 231A students [S1, unofficial]. It applies neural network compression techniques, specifically magnitude pruning, to the regression task of rendering 3D scenes, extending the success of pruning in classification tasks to neural functional representations [S1, unofficial]. It is applied to NeRF models trained on the Lego and Fern datasets [S1, unofficial].

## Sources
[S1] Neural 3D Scene Compression via Model Compression, https://doi.org/10.48550/arxiv.2105.03120, fetched 2026-10-28 (unofficial)
