# Lossless-INR

Also called: Lossless Volumetric Implicit Neural Representations

## Overview
Lossless-INR is a framework for 3D scientific volumetric data that achieves zero bit-error rate and bit-exact reconstruction by decomposing voxel values into binary bit-planes and reformulating reconstruction as a per-bit binary classification task [S1, unofficial]. Unlike existing INR-based methods which are inherently lossy and leave a persistent gap from original data even with increased capacity, Lossless-INR guarantees exact reconstruction [S1, unofficial]. It sets itself apart from siblings like [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md) by combining bit-plane decomposition with octree block partitioning and ternary feature grids to make the optimization of zero-error classification tractable while keeping the representation compact [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D volumetric dataset where each voxel value is represented by $B$ bits of precision [S1, unofficial].
- **Output:** A set of neural network parameters (one per octree leaf block) that define a continuous function $F_\Theta: \mathbb{R}^4 \rightarrow \mathbb{R}$ for each bit index $i \in \{0, \dots, B-1\}$ [S1, unofficial]. The network output is quantized to $\{0, 1\}$ for bit classification [S1, unofficial]. The final output is the reconstructed volume $V(\mathbf{x})$ which matches the ground truth exactly [S1, unofficial].

**Data Structures:**
1.  **Octree:** Hierarchical partitioning of the volume space [S1, unofficial].
    -   Root level: Uniform blocks of size $64^3$ [S1, unofficial].
    -   Leaf level: Minimum block size of $16^3$ [S1, unofficial].
    -   Structure: Each node represents a spatial block. Nodes are subdivided into 8 children if the block cannot be fit losslessly [S1, unofficial].
2.  **Ternary Feature Grid Network (per block):**
    -   **Hash Grids:**
        -   One 4D hash grid operating on coordinates $(x, y, z, i)$, where $i$ is the bit index [S1, unofficial].
        -   Four 3D hash grids, each operating on a distinct triplet of axes [S1, unofficial].
        -   Grid Configuration: 4-level multi-resolution hash grid with hashmap size $2^{17}$ and feature dimension 2 per entry [S1, unofficial].
        -   Weight Constraint: Grid weights are constrained to a ternary set, resulting in values $\{-\gamma, 0, +\gamma\}$ [S1, unofficial].
    -   **MLP Decoder:**
        -   Input: Concatenated feature vectors from the 4D and 3D hash grids [S1, unofficial].
        -   Architecture: 3-layer MLP with 64 hidden units [S1, unofficial].
        -   Output: Continuous scalar value, quantized to $\{0, 1\}$ for bit classification [S1, unofficial].
        -   Precision: MLP decoder weights remain at full precision (floating-point) [S1, unofficial].

**Numbered Steps:**
1.  **Bit-Plane Decomposition:** For a volume with $B$ bits of precision, decompose each voxel value $V(x,y,z)$ into $B$ binary bit-planes $\{b_0, \dots, b_{B-1}\}$ [S1, unofficial]. Each bit-plane $b_i(x,y,z)$ contains the $i$-th bit of the voxel value at position $(x,y,z)$ [S1, unofficial].
2.  **Octree Initialization:** Start with a uniform partition of the volume into non-overlapping blocks of size $64^3$ [S1, unofficial].
3.  **Sequential Block Optimization:** For each block:
    a. Initialize a separate network $f_\theta$ for the block [S1, unofficial].
    b. Optimize $f_\theta$ for each bit index $i \in \{0, \dots, B-1\}$ using binary cross-entropy loss:
       $$ \hat{\theta} = \arg \min_\theta \mathcal{L}(b_i(x,y,z), f_\theta(x,y,z,i)) $$
       where $\mathcal{L}$ is binary cross-entropy [S1, unofficial].
    c. Training parameters: Adam optimizer, initial learning rate $10^{-2}$, cosine annealing to $10^{-5}$, batch size 32,000, max 2,000 iterations [S1, unofficial].
    d. Early stopping: Stop if zero bit errors are achieved for all bits in the block [S1, unofficial].
    e. **Leaf Check:** If $f_\theta$ predicts all bits correctly for all $i$, accept the block as an octree leaf [S1, unofficial].
    f. **Subdivision:** If any bit is predicted incorrectly, subdivide the block into 8 smaller children (minimum size $16^3$) and repeat optimization for each child [S1, unofficial].
4.  **Ternary Parameterization:** During training, constrain the hash grid weights $W$ to a ternary set to reduce storage cost [S1, unofficial].
    a. Compute scale $\gamma = \frac{\sum_j |W_j|}{n}$, where $n$ is the number of weights [S1, unofficial].
    b. Compute quantized weights: $f_W = \gamma \cdot \text{RoundClip}\left(\frac{W}{\gamma+\epsilon}, -1, 1\right)$ [S1, unofficial].
    c. Resulting weights take values $\{-\gamma, 0, +\gamma\}$ [S1, unofficial].
5.  **Reconstruction:** To reconstruct the voxel value at $(x,y,z)$:
    a. Query the network $f_\theta$ for each bit index $i$ to get a continuous output [S1, unofficial].
    b. Quantize the output to $\{0, 1\}$ using $Q(\cdot)$ [S1, unofficial].
    c. Recompose the value:
       $$ V(x,y,z) = \frac{1}{2^B - 1} \sum_{i=0}^{B-1} 2^i Q(f_\theta(x,y,z,i)) $$
    d. If every bit is predicted correctly, $V(x,y,z)$ equals the ground truth exactly [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def round_clip(value, min_val, max_val):
    return np.round(np.clip(value, min_val, max_val))

def ternary_parameterize(W, epsilon=1e-8):
    gamma = np.mean(np.abs(W))
    if gamma < epsilon: gamma = epsilon
    return gamma * round_clip(W / (gamma + epsilon), -1.0, 1.0)

class BlockNetwork:
    def __init__(self, feature_dim=2, hidden_units=64):
        # One 4D hash grid on (x, y, z, i) and four 3D hash grids on axis triplets
        self.g4d = np.random.randn(2**17, feature_dim)
        self.g3d = [np.random.randn(2**17, feature_dim) for _ in range(4)]
        # MLP decoder stays at full precision
        self.W1 = np.random.randn(feature_dim * 5, hidden_units)
        self.b1 = np.zeros(hidden_units)
        self.W2 = np.random.randn(hidden_units, hidden_units)
        self.b2 = np.zeros(hidden_units)
        self.W3 = np.random.randn(hidden_units, 1)
        self.b3 = np.zeros(1)

    def parameters(self):
        return [self.g4d] + self.g3d + [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def forward(self, x, y, z, bit_idx):
        # [G] Standard multi-resolution hash grid lookup with trilinear interpolation
        f4 = np.mean(self.g4d, axis=0)
        f3s = [np.mean(g, axis=0) for g in self.g3d]
        features = np.concatenate([f4] + f3s)
        h = np.maximum(0, features @ self.W1 + self.b1)
        h = np.maximum(0, h @ self.W2 + self.b2)
        return (h @ self.W3 + self.b3).flatten()

def optimize_block(coords, bits, max_iter=2000, lr=1e-2, batch_size=32000):
    net = BlockNetwork()
    # [G] Standard Adam optimizer state initialization
    m = {id(p): np.zeros_like(p) for p in net.parameters()}
    v = {id(p): np.zeros_like(p) for p in net.parameters()}
    t = 0
    for _ in range(max_iter):
        for i in range(bits.shape[1]):
            batch_idx = np.random.choice(len(coords), size=batch_size, replace=False)
            batch_c = coords[batch_idx]
            out = np.array([net.forward(c[0], c[1], c[2], i) for c in batch_c])
            out_c = np.clip(out, 1e-7, 1 - 1e-7)
            loss = -np.mean(bits[batch_idx, i] * np.log(out_c) + (1 - bits[batch_idx, i]) * np.log(1 - out_c))
            # [G] Standard automatic differentiation to compute gradients
            grads = [np.zeros_like(p) for p in net.parameters()]
            # Apply ternary constraint to hash grids
            net.g4d = ternary_parameterize(net.g4d)
            net.g3d = [ternary_parameterize(g) for g in net.g3d]
        # Early stopping check
        preds = np.array([[1 if net.forward(c[0], c[1], c[2], i) >= 0.5 else 0 for i in range(bits.shape[1])] for c in coords])
        if np.array_equal(preds, bits):
            return net
    return None

def reconstruct_volume(octree_leaves, shape, B):
    vol = np.zeros(shape)
    for x in range(shape[0]):
        for y in range(shape[1]):
            for z in range(shape[2]):
                val = 0
                for i in range(B):
                    # [G] Standard octree spatial query to find containing leaf block
                    blk = octree_leaves.find_leaf(x, y, z)
                    pred = 1 if blk.forward(x, y, z, i) >= 0.5 else 0
                    val += pred * (2 ** i)
                vol[x, y, z] = val / (2**B - 1)
    return vol
```

**Parameters:**
-   $B$: Number of bits per voxel value (e.g., 8, 16, 32). Determines the number of bit-planes [S1, unofficial].
-   Hash Grid Size: $2^{17}$ for the 4-level multi-resolution hash grid [S1, unofficial].
-   Feature Dimension: 2 dimensions per entry in the hash grids [S1, unofficial].
-   Training Hyperparameters: Adam optimizer, initial LR $10^{-2}$, cosine annealing to $10^{-5}$, batch size 32,000, max 2,000 iterations per block [S1, unofficial].
-   Block Sizes: Initial uniform blocks $64^3$, minimum leaf size $16^3$ [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Precision:** Directly applying lossless INR to 3D data is non-trivial because driving bit error to zero requires substantial model capacity [S1, unofficial]. Small reconstruction errors in existing INRs propagate through the DVR pipeline (transfer function lookups, gradient estimation) leading to incorrect colors and lighting [S1, unofficial].
-   **Boundaries:** The octree subdivision stops at $16^3$ [S1, unofficial]. If a block of this size cannot be fit losslessly, the method fails to converge for that region.
-   **Degenerate Input:** Without block partitioning, neither floating-point nor ternary grids achieve lossless reconstruction and exhibit high BER [S1, unofficial].
-   **Binary Grid Limitation:** Using a binary grid (weights $\{-1, 0, 1\}$ without scaling) yields the most compact model but cannot drive BER to zero, failing lossless representation [S1, unofficial].

## Subtopics

### Octree Block Partitioning
Adaptively subdivides complex volumes into smaller local blocks to match model capacity to local complexity [S1, unofficial]. Sets itself apart by enabling lossless fitting of high-frequency details that a single network cannot capture [S1, unofficial]. Choose when data complexity varies significantly across the volume [S1, unofficial].

### Ternary Feature Grid Network
Constrains hash grid weights to $\{-\gamma, 0, +\gamma\}$ to reduce storage cost by 20x compared to floating-point grids while maintaining lossless reconstruction [S1, unofficial]. Sets itself apart by enabling extreme low-bit storage without sacrificing the zero-error guarantee [S1, unofficial]. Choose when memory efficiency is critical [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Training time is substantially higher than baselines, especially on complex data (e.g., foot, vortex) requiring fine-level blocks [S1, unofficial]. Training cost grows with the number of blocks due to sequential optimization [S1, unofficial]. On large-scale volumes, optimization could take several days [S1, unofficial].
-   **Memory Complexity:** Model size is relatively large and can even be larger than the original volume [S1, unofficial]. However, the ternary grid achieves a model size 20x smaller than its floating-point counterpart [S1, unofficial].
-   **Measured Performance:**
    -   **Foot Dataset (66.8 MB):** PSNR $+\infty$, LPIPS 0.0000, BER 0.0000, Training Time 22.20 min [S1, unofficial].
    -   **Engine Dataset (61.0 MB):** PSNR $+\infty$, LPIPS 0.0000, BER 0.0000, Training Time 2.20 min [S1, unofficial].
    -   **Tooth Dataset (12.5 MB):** PSNR $+\infty$, LPIPS 0.0000, BER 0.0000, Training Time 0.94 min [S1, unofficial].
    -   **MRI-woman Ablation:** Ternary grid yields 0.0000 BER, 39.2 MB model size [S1, unofficial]. Floating-point grid yields 0.0000 BER, 794.4 MB model size [S1, unofficial]. Binary grid yields 0.0029 BER, 24.6 MB model size [S1, unofficial].
-   **Strengths:** Guarantees exact reconstruction (zero BER) [S1, unofficial]. Enables faithful rendering and downstream analysis without error propagation [S1, unofficial]. Compact compared to full-precision INRs [S1, unofficial].
-   **Limitations:** High training time [S1, unofficial]. Large model size compared to original volume [S1, unofficial]. Sequential optimization hinders scaling to very large volumes [S1, unofficial].
-   **When to Use:** Scientific volumetric data where bit-exact reconstruction is required for analysis or archival [S1, unofficial].
-   **When Not to Use:** Real-time rendering where speed is critical, or when approximate reconstruction is acceptable [G].

## Background
Lossless-INR addresses the limitation of existing INR-based methods for volumetric data, which are inherently lossy and leave a persistent gap from original data even with increased capacity [S1, unofficial]. It shares the same multi-resolution hash grid backbone as Instant-NGP [S1, unofficial] but reformulates the problem as per-bit binary classification [S1, unofficial]. It is used for 3D scientific volumetric data representation, compression, rendering, and downstream analysis tasks like computing derived fields or extracting topology [S1, unofficial].

## Sources
[S1] Lossless-INR: Lossless Volumetric Implicit Neural Representations, https://arxiv.org/abs/2607.18150v1, fetched 2026-10-26 (unofficial)
