# Global Quantization

Also called: Global shared parameter table quantization

## Overview
Global quantization is a compression strategy for neural volume representations that maintains a single shared parameter table for all independent small Multi-Layer Perceptrons (MLPs) within a specific scale, rather than quantizing each network locally [S1]. It solves the redundancy problem where distinct spatial blocks often contain similar content, allowing different MLPs to map to the same floating-point parameters [S1]. Unlike local quantization methods which treat each MLP in isolation, this approach leverages cross-MLP similarity to achieve higher compression ratios with minimal performance degradation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of independent small MLPs encoding disjoint volumetric blocks at a specific scale; the weight quantization precision in bits, $\beta$ [S1].
*   **Output:** A single global shared parameter table of floating-point values; a set of $\beta$-bit indices mapping each MLP's weights and biases to entries in this table [S1].

**Data Structures:**
1.  **Global Shared Parameter Table:** A list of $2^\beta$ floating-point values [S1]. This table is shared across all MLPs in the current scale [S1].
2.  **Index Map:** For each MLP and each layer, a tensor of $\beta$-bit integers [G]. Each integer corresponds to an index in the Global Shared Parameter Table [G].

**Parameters:**
*   $\beta$: The number of bits used for local quantization precision. Typical value: 7 [S1].

**Steps:**
1.  **Global Clustering:** For a specific layer across all MLPs in the scale, collect all unpruned weights [S1]. Apply standard k-means clustering to group these weights into $2^\beta$ clusters [S1].
2.  **Parameter Assignment:** Assign each cluster center to a unique entry in the Global Shared Parameter Table [S1].
3.  **Index Mapping:** Replace the original weights in every MLP's layer with $\beta$-bit indices pointing to the corresponding cluster center in the Global Shared Parameter Table [S1].
4.  **Bias Quantization:** Apply the same clustering and indexing process to the biases of all MLPs in the scale, adding them to the shared parameter table to boost compression ratio under similar reconstruction accuracy [S1].
5.  **Fine-Tuning:** Fix the parameter indices (the mapping from weights to table entries) and fine-tune the floating-point values in the Global Shared Parameter Table via backpropagation to minimize reconstruction error [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def global_quantization(mlps, beta):
    """
    mlps: List of MLP objects, each containing layers with weights and biases.
    beta: Quantization precision in bits.
    """
    num_clusters = 2 ** beta
    global_weight_table = []
    global_bias_table = []
    all_index_maps = []

    for layer_idx in range(mlps[0].num_layers):
        all_weights = []
        all_biases = []
        mlp_weight_counts = []
        mlp_bias_counts = []

        for mlp in mlps:
            layer = mlp.layers[layer_idx]
            w_flat = [w for w in layer.weights.flatten()]
            b_flat = [b for b in layer.biases.flatten()]
            all_weights.extend(w_flat)
            all_biases.extend(b_flat)
            mlp_weight_counts.append(len(w_flat))
            mlp_bias_counts.append(len(b_flat))

        # Standard k-means clustering [G]
        weight_centers, weight_labels = kmeans(all_weights, num_clusters)
        bias_centers, bias_labels = kmeans(all_biases, num_clusters)

        global_weight_table.extend(weight_centers)
        global_bias_table.extend(bias_centers)

        mlp_indices_map = []
        w_offset = 0
        b_offset = 0
        for i, mlp in enumerate(mlps):
            w_labels = weight_labels[w_offset : w_offset + mlp_weight_counts[i]]
            b_labels = bias_labels[b_offset : b_offset + mlp_bias_counts[i]]
            w_offset += mlp_weight_counts[i]
            b_offset += mlp_bias_counts[i]
            mlp_indices_map.append({
                'weight_indices': w_labels.reshape(mlp.layers[layer_idx].weights.shape),
                'bias_indices': b_labels.reshape(mlp.layers[layer_idx].biases.shape)
            })
        all_index_maps.append(mlp_indices_map)

    # Fine-tuning: fix indices, update shared tables via backpropagation [S1]
    # Standard gradient descent updates global_weight_table and global_bias_table
    # based on reconstruction loss, keeping indices constant [S1].
    return global_weight_table, global_bias_table, all_index_maps

def kmeans(data, k, max_iters=100):
    # Initialize centroids randomly from data
    centroids = data[:k].copy()
    for _ in range(max_iters):
        # Assign each point to nearest centroid
        labels = []
        for point in data:
            dists = [sum((p - c)**2 for p, c in zip(point, centroid)) for centroid in centroids]
            labels.append(dists.index(min(dists)))
        # Update centroids
        new_centroids = []
        for i in range(k):
            cluster_points = [data[j] for j in range(len(data)) if labels[j] == i]
            if cluster_points:
                new_centroids.append([sum(p[d] for p in cluster_points) / len(cluster_points) for d in range(len(point))])
            else:
                new_centroids.append(centroids[i])
        if new_centroids == centroids:
            break
        centroids = new_centroids
    return centroids, labels
```

**Edge Cases and Pitfalls:**
*   **Precision:** Lower $\beta$ reduces representational capacity and increases reconstruction error [S1].
*   **Memory Access:** Inference requires gathering values from the global table via indices, which may increase latency compared to local weights [G].
*   **Degenerate Input:** Not given in the sources.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Model size reduced by ~2x compared to local quantization at similar PSNR (e.g., 0.49 MB vs 0.93 MB on asteroids dataset) [S1].
*   **Strengths:** High compression ratio; leverages redundancy across spatial blocks; uses standard k-means [S1].
*   **Limitations:** Requires joint quantization of all MLPs in a scale; fine-tuning is necessary to recover accuracy [S1].
*   **When to use:** Encoding volumetric data with spatially correlated blocks using multiple small MLPs [S1].
*   **When not to use:** When MLPs encode highly distinct content or when global table lookup latency is prohibitive [G].

## Background
Global quantization was introduced in the context of Efficient Compressive Neural Representation (ECNR) for time-varying volumetric datasets [S1]. Prior quantization approaches focused on single neural networks, but ECNR identified that multiple independent small MLPs could share parameters due to similar content in different blocks [S1]. The method was evaluated on asteroids and supernova-1 datasets, demonstrating superior reconstruction accuracy and smaller model sizes compared to standard pruning and local quantization [S1].

## Sources
[S1] ECNR: Efficient Compressive Neural Representation of Time-Varying Volumetric Datasets, https://doi.org/10.1109/pacificvis60374.2024.00017, fetched 2026-10-26
