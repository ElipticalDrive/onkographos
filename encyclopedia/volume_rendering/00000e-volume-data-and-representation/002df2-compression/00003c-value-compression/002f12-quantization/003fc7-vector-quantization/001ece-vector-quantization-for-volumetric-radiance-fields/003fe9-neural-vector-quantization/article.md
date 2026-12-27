# Neural Vector Quantization

Also called: Neural VQ, VQ with Neural Decoders

## Overview
Neural Vector Quantization (NVQ) is a compression technique for 3D Gaussian Splatting that reduces storage costs by partitioning attribute vectors into sub-vectors, quantizing them via multiple codebooks, and reconstructing features using lightweight neural decoders [S1, unofficial]. Unlike traditional vector quantization that uses a single codebook for the entire attribute vector, NVQ employs a sub-vector decomposition strategy to enhance representation flexibility and mitigate codeword collisions [S1, unofficial]. It distinguishes itself from sibling methods like VQRF by integrating neural decoding for spherical harmonics (SH) components, thereby eliminating the need to store high-dimensional SH coefficients directly for every Gaussian [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D Gaussian attribute vectors $z \in \mathbb{R}^{KL}$, where $K$ is the number of clusters and $L$ is the length of each sub-vector [S1, unofficial].
*   **Output:** Compressed bitstream containing Huffman-encoded indices, quantized MLP parameters, and decomposed SH components [S1, unofficial].

**Data Structures:**
1.  **Codebooks:** $K$ separate codebooks $C_k \in \mathbb{R}^{B \times L}$, where $B$ is the number of codewords per subspace and $L$ is the sub-vector length [S1, unofficial].
2.  **Neural Decoders:** Two Multi-Layer Perceptrons (MLPs), $\text{MLP}_d$ and $\text{MLP}_v$, for diffuse and view-dependent components [S1, unofficial].
    *   **Layout:** Single hidden layer with 64 neurons [S1, unofficial].
    *   **Precision:** Quantized to 16-bit [S1, unofficial].
3.  **Decomposed Features:** Diffuse component $h_d \in \mathbb{R}^3$ and view-dependent component $h_v \in \mathbb{R}^3$ [S1, unofficial].

**Steps:**
1.  **Partitioning:** Partition the Gaussian attribute vector $z$ into $K$ clusters $\{z_1, z_2, \dots, z_K\}$ of length $L$ using K-Means clustering [S1, unofficial]. The sources specify that attributes are partitioned into five groups of sub-vectors [S1, unofficial].
2.  **Clustering:** Cluster each group of sub-vectors using K-Means to generate $K$ independent codebooks [S1, unofficial].
3.  **Quantization:** Quantize each cluster $z_k$ using its own codebook $C_k$ by finding the nearest codeword index [S1, unofficial].
4.  **SH Decomposition:** Decompose the learned SH feature $Y$ into a diffuse component $h_d \in \mathbb{R}^3$ and a view-dependent component $h_v \in \mathbb{R}^3$ via NVQ [S1, unofficial].
5.  **Neural Reconstruction:** Compute the final SH features for rendering using the MLPs:
    $$ f_d = \text{MLP}_d(h_d, h_v), \quad f_v = \text{MLP}_v(h_d, h_v) $$
    where $f_d$ and $f_v$ are the diffuse and view-dependent spherical harmonics components, respectively [S1, unofficial].
6.  **Entropy Coding:** Apply Huffman coding to encode the sequences of quantized attributes (indices) at the end of training to reduce bitstream size [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neural_vector_quantization_compress(attributes, sh_features, mlp_d_w, mlp_v_w, k=5, b=256, l=3):
    """
    Compress Gaussian attributes and SH features using Neural Vector Quantization.
    attributes: list of vectors z, each of shape (K*L,)
    sh_features: list of SH feature vectors Y
    mlp_d_w, mlp_v_w: raw weights for diffuse and view-dependent MLPs
    """
    # 1. Partition each attribute vector z into K sub-vectors of length L
    sub_vectors = [[z[i*l : (i+1)*l] for i in range(k)] for z in attributes]

    # 2. Train K codebooks using K-Means on each sub-vector group
    codebooks = []
    for i in range(k):
        group = [sv[i] for sv in sub_vectors]
        codebooks.append(kmeans_clustering(group, b))

    # 3. Quantize each sub-vector to the index of its nearest codeword
    quantized_indices = []
    for sv_list in sub_vectors:
        group_indices = []
        for i, sv in enumerate(sv_list):
            dists = [sum((sv[d] - codebooks[i][c][d])**2 for d in range(l)) for c in range(b)]
            group_indices.append(dists.index(min(dists)))
        quantized_indices.append(group_indices)

    # 4. Decompose SH features Y into diffuse (h_d) and view-dependent (h_v) components
    h_d_list, h_v_list = decompose_sh_features(sh_features)

    # 5. Quantize MLP weights to 16-bit precision (exact scaling range not specified in sources [G])
    mlp_d_q = quantize_to_16bit(mlp_d_w)
    mlp_v_q = quantize_to_16bit(mlp_v_w)

    # 6. Huffman encode the sequence of quantized indices
    flat_indices = [idx for group in quantized_indices for idx in group]
    huffman_codes = build_huffman_codes(flat_indices)

    return {
        "codebooks": codebooks,
        "indices": quantized_indices,
        "h_d": h_d_list,
        "h_v": h_v_list,
        "mlp_d_weights": mlp_d_q,
        "mlp_v_weights": mlp_v_q,
        "huffman_codes": huffman_codes
    }

def kmeans_clustering(data, k):
    """Lloyd's K-Means algorithm to find k centroids."""
    centroids = data[:k]
    dim = len(data[0])
    for _ in range(10):
        assignments = [[] for _ in range(k)]
        for point in data:
            dists = [sum((point[d] - centroids[j][d])**2 for d in range(dim)) for j in range(k)]
            assignments[dists.index(min(dists))].append(point)
        new_centroids = []
        for cluster in assignments:
            if cluster:
                new_centroids.append([sum(p[d] for p in cluster) / len(cluster) for d in range(dim)])
            else:
                new_centroids.append(centroids[len(new_centroids)])
        centroids = new_centroids
    return centroids

def decompose_sh_features(Y):
    """Decompose spherical harmonics feature vector Y into R^3 diffuse and view-dependent components [G]."""
    h_d = Y[:3]
    h_v = Y[3:6]
    return h_d, h_v

def quantize_to_16bit(values):
    """Scale floats to 16-bit integer range [-32768, 32767]."""
    return [int(round(v * 32767)) for v in values]

def build_huffman_codes(data):
    """Construct Huffman prefix codes from frequency counts."""
    freq = {}
    for x in data:
        freq[x] = freq.get(x, 0) + 1
    nodes = sorted([(v, k) for k, v in freq.items()], key=lambda x: x[0])
    while len(nodes) > 1:
        left = nodes.pop(0)
        right = nodes.pop(0)
        merged = (left[0] + right[0], (left[1], right[1]))
        nodes.append(merged)
        nodes.sort(key=lambda x: x[0])
    codes = {}
    stack = [(nodes[0][1], '')]
    while stack:
        node, prefix = stack.pop()
        if isinstance(node, tuple) and len(node) == 2:
            stack.append((node[0], prefix + '0'))
            stack.append((node[1], prefix + '1'))
        else:
            codes[node] = prefix
    return codes
```

**Parameters:**
*   $K$: Number of clusters/sub-vectors. Sources specify 5 groups [S1, unofficial].
*   $B$: Number of codewords per subspace. Not given in the sources.
*   $L$: Length of each sub-vector. Not given in the sources.
*   MLP Hidden Size: 64 neurons [S1, unofficial].
*   MLP Precision: 16-bit [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Codeword Collisions:** Using a single codebook for the entire vector can lead to collisions. NVQ mitigates this by using multiple codebooks [S1, unofficial].
*   **Training Coupling:** The network (MLPs) is trained jointly with the 3D Gaussian primitives for 30k iterations to ensure learned features are tightly coupled with the Gaussian representation [S1, unofficial].
*   **Pruning:** NVQ is often combined with contribution-based pruning to remove Gaussians with low opacity and scale, further decreasing storage costs [S1, unofficial].

## Subtopics

### [Gaussian Parameter Compression via Codebooks and Adaptive Quantization](11802-gaussian-parameter-compression-via-codebooks-and-adaptive-qu.md)
This method addresses the excessive memory footprint of 3D Gaussian Splatting by compressing Gaussian attributes (opacity, scales, rotations, and spherical harmonic coefficients) into compact codebooks using vector quantization (VQ) and adaptive quantization modules. It distinguishes itself from sibling methods by combining sensitivity-aware clustering for codebook generation with entropy-constrained or adaptive quantization steps to minimize storage while preserving visual fidelity, achieving compression ratios of 10–20×.

### Quantized Distilled Low-Rank NeRF (QDLR-NeRF) Quantization
This is a minor variant where the final compression step involves quantizing Tensor Train (TT) components of a distilled low-rank NeRF (DLR-NeRF) using a learned global codebook and Huffman coding [S2, unofficial]. It quantizes values within $[-1, 1]$ using the global codebook $C$ and larger values outside this interval using a uniform 16-bit quantizer [S2, unofficial]. Biases are converted to 16 bits, and all values are Huffman coded [S2, unofficial]. The number of centroids $N$ in the global codebook is not specified in the sources [S2, unofficial].

## Operating characteristics
*   **Storage Reduction:** NVQ substantially minimizes overall storage costs by eliminating the need to store high-dimensional SH coefficients directly for every Gaussian [S1, unofficial].
*   **Rendering Speed:** Achieves faster rendering speed on mobile devices compared to uncompressed baselines [S1, unofficial].
*   **Hardware:** Designed for deployment on storage-constrained devices like mobile phones [S1, unofficial].
*   **Strengths:** Reduces memory footprint, mitigates codeword collisions, simplifies lookup operations, and accelerates training with lightweight MLPs [S1, unofficial].
*   **Limitations:** Requires joint training of MLPs and Gaussian primitives, which may increase training complexity [S1, unofficial].

## Background
NVQ was introduced in the context of deploying 3D Gaussian Splatting on mobile devices to reduce storage usage and improve rendering speed [S1, unofficial]. It builds on sub-vector decomposition strategies [S1, unofficial]. The related QDLR-NeRF method was developed for light field compression, distilling information from a low-rank NeRF into a smaller dimension via Tensor Train decomposition before quantization [S2, unofficial].

## Sources
[S1] Mobile-GS: Real-time Gaussian Splatting for Mobile Devices, https://doi.org/10.48550/arXiv.2603.11531, fetched 2026-10-29 (unofficial)
[S2] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
