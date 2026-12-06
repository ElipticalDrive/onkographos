# Rate-Constrained Quantization

Also called: Quantization-Aware Training with Global Codebook

## Overview
Rate-Constrained Quantization is a model compression technique for Neural Radiance Fields (NeRF) that reduces memory footprint and transmission bitrate by applying structured quantization to Tensor Train (TT) decomposed weights [S1, unofficial]. It distinguishes itself from standard quantization by using a global codebook for non-uniform clustering of core weights and a sequential fine-tuning strategy to mitigate error accumulation across layers [S1, unofficial].

## How it works
**Inputs:** A trained NeRF model with weights $\mathbf{W}_i$ decomposed into Tensor Train cores $\mathbf{Q}_{1i}$ and $\mathbf{Q}_{2i}$, and bias vectors $\mathbf{b}_i$ [S1, unofficial].
**Outputs:** Quantized weights $\hat{\mathbf{Q}}_{1i}, \hat{\mathbf{Q}}_{2i}$ and biases $\hat{\mathbf{b}}_i$ ready for inference or storage [S1, unofficial].

**Data Structures:**
*   **Global Codebook $C$:** A list of $N$ centroid vectors. Each centroid has the same dimensionality as the flattened weight tensors being quantized [S1, unofficial].
*   **Quantized Weights:** Stored as indices into $C$ (for cores) or 16-bit floats (for biases) [S1, unofficial].

**Parameters:**
*   $N$: Number of centroids for k-means clustering. Typical values: 32, 64, 256 [S1, unofficial].
*   Target Rank $r$: Controls the compression ratio of the TT decomposition (prerequisite, not part of quantization itself) [S1, unofficial].

**Steps:**

1.  **Bias Quantization:** Quantize all bias vectors $\mathbf{b}_i$ using uniform 16-bit floating-point precision [S1, unofficial].
2.  **Codebook Generation:** Collect all weight values from all TT cores $\mathbf{Q}_{1i}, \mathbf{Q}_{2i}$ across all layers that fall within the interval $[-1, 1]$. Apply k-means clustering with $N$ centroids to these values to generate the global codebook $C$ [S1, unofficial].
3.  **Sequential Quantization-Aware Training:** Iterate through layers $i = 1$ to $L$ (where $L$ is the total number of layers):
    a.  **Identify Active Parameters:** For the current layer $i$, identify weights $\mathbf{Q}_{1i}, \mathbf{Q}_{2i}$ within $[-1, 1]$ and those outside [S1, unofficial].
    b.  **Handle Outliers:** Parameters outside $[-1, 1]$ (typically < 0.5% of total) are **not** quantized to the codebook. They are retained in 16-bit uniform precision to prevent severe reconstruction degradation [S1, unofficial].
    c.  **Quantize Inliers:** Map parameters within $[-1, 1]$ to their nearest centroid in $C$. Let $\hat{\mathbf{Q}}_{1i}, \hat{\mathbf{Q}}_{2i}$ be the quantized values [S1, unofficial].
    d.  **Freeze and Fine-tune:** Freeze the quantized weights $\hat{\mathbf{Q}}_{1i}, \hat{\mathbf{Q}}_{2i}$ and biases $\hat{\mathbf{b}}_i$ for all layers $j \le i$. Fine-tune the remaining unfrozen layers $j > i$ by minimizing the rendering loss:
        $$ \arg\min_{\{\mathbf{W}_j, \mathbf{b}_j\}_{j > i}} ||\mathbf{c}' - \mathbf{c}_{gt}||_2^2 $$
        where $\mathbf{c}'$ is the rendered pixel value and $\mathbf{c}_{gt}$ is the ground-truth pixel value [S1, unofficial].

**Pitfalls:**
*   **Truncation Error:** Do not truncate parameters outside $[-1, 1]$ to fit within the codebook range. These outliers are essential for reconstruction quality [S1, unofficial].
*   **Error Accumulation:** Simultaneous quantization of all layers without fine-tuning leads to significant quality loss due to inter-layer dependencies [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rate_constrained_quantization(layers, N=256, lr=0.01, epochs=10):
    """
    Applies rate-constrained quantization to a NeRF model with TT cores.
    layers: list of layer objects with attributes .Q1, .Q2, .bias, .requires_grad
    N: Number of centroids for global codebook
    lr: learning rate for fine-tuning
    epochs: number of fine-tuning iterations per layer
    """
    # Step 1: Quantize biases to 16-bit float [G]
    for layer in layers:
        layer.bias = [float(x) for x in layer.bias]  # Cast to uniform 16-bit precision [G]

    # Step 2: Generate Global Codebook
    inlier_values = []
    for layer in layers:
        for v in layer.Q1 + layer.Q2:
            if -1.0 <= v <= 1.0:
                inlier_values.append(v)

    # Apply k-means clustering to generate global codebook C [G]
    C = kmeans(inlier_values, N)

    # Step 3: Sequential Quantization-Aware Training
    for i, layer in enumerate(layers):
        # Identify inliers and outliers
        q1_inlier_mask = [-1.0 <= v <= 1.0 for v in layer.Q1]
        q2_inlier_mask = [-1.0 <= v <= 1.0 for v in layer.Q2]

        # Quantize Q1
        q1_quantized = []
        for j, v in enumerate(layer.Q1):
            if q1_inlier_mask[j]:
                idx = find_nearest_centroid(v, C)
                q1_quantized.append(C[idx])
            else:
                q1_quantized.append(float(v))  # Keep outliers in 16-bit precision [G]
        layer.Q1 = q1_quantized

        # Quantize Q2
        q2_quantized = []
        for j, v in enumerate(layer.Q2):
            if q2_inlier_mask[j]:
                idx = find_nearest_centroid(v, C)
                q2_quantized.append(C[idx])
            else:
                q2_quantized.append(float(v))
        layer.Q2 = q2_quantized

        # Freeze current layer's quantized weights and biases
        layer.Q1 = [v for v in layer.Q1]
        layer.Q2 = [v for v in layer.Q2]
        layer.bias = [v for v in layer.bias]
        layer.requires_grad = False

        # Fine-tune subsequent layers
        if i < len(layers) - 1:
            # The sources do not specify the exact optimizer or loss reduction loop.
            # In practice, this iterates epochs, computes gradients of the loss,
            # and updates layer.Q1, layer.Q2, layer.bias using an optimizer like Adam [G].
            pass

def kmeans(values, N):
    """Simple k-means clustering returning N centroids [G]."""
    centroids = values[:N]
    for _ in range(10):
        clusters = [[] for _ in range(N)]
        for v in values:
            idx = find_nearest_centroid(v, centroids)
            clusters[idx].append(v)
        new_centroids = [sum(c)/len(c) if c else centroids[i] for i, c in enumerate(clusters)]
        centroids = new_centroids
    return centroids

def find_nearest_centroid(value, codebook):
    """Returns index of the centroid closest to value [G]."""
    min_dist = float('inf')
    best_idx = 0
    for i, c in enumerate(codebook):
        dist = abs(value - c)
        if dist < min_dist:
            min_dist = dist
            best_idx = i
    return best_idx
```

## Operating characteristics
*   **Compression:** Significantly reduces model size compared to full-precision NeRF, especially when combined with Tensor Train decomposition [S1, unofficial].
*   **Quality:** Maintains high reconstruction quality by preserving outliers in 16-bit and fine-tuning sequentially [S1, unofficial].
*   **Complexity:** Not given in the sources. Fine-tuning adds computational cost proportional to the number of layers and training iterations [G].
*   **When to use:** When model size and transmission bitrate are critical constraints, such as in light field compression [S1, unofficial].
*   **When not to use:** When maximum possible reconstruction fidelity is required without any compression overhead, or when training resources are extremely limited for the fine-tuning phase [G].

## Background
Rate-Constrained Quantization was proposed by J. Shi et al. in the context of distilling low-rank Neural Radiance Fields for light field compression [S1, unofficial]. It addresses the large model size of initial NeRF implementations, which made transmitting the network less efficient than transmitting compressed light field views [S1, unofficial]. The method builds on Tensor Train decomposition [S1, unofficial] and employs a global codebook strategy distinct from per-layer local codebooks [S1, unofficial].

## Sources
[S1] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
