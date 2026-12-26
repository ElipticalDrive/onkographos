# Computational Deformation Field (CDF)

Also called: DHE multi-hash construction, Hash Feature Decoder

## Overview
The Computational Deformation Field (CDF) is a storage-efficient method for synthesizing spatial deformation features on-the-fly in dynamic 3D Gaussian Splatting, replacing large learnable multi-resolution hash tables with a neural decoder [S1]. It solves the memory bottleneck of explicit storage in dynamic scenes by using a compact neural function to generate deformation features at query time, reducing the memory footprint compared to prior works that rely on deep hash grid hierarchies [S1]. Unlike [4D Neural Voxel Splatting](16404-4d-neural-voxel-splatting.md), which relies on different voxelization strategies, CDF specifically utilizes a Dense Hash Encoding (DHE) multi-hash construction combined with a Hash Feature Decoder to balance storage efficiency and representational capacity [S1].

## How it works
**Inputs:**
*   Primitive center coordinate in canonical space: $\mu \in \mathbb{R}^3$ [S1].
*   Timestamp: $t$ [S1].
*   Grid resolution: $R$ [S1].
*   Number of parallel hash functions: $k=128$ [S1].
*   Hash parameters: Matrix $A \in \mathbb{Z}^{k \times 3}$, vector $b \in \mathbb{Z}^k$, large prime $P$, and modulo basis $m$ [S1].
*   Number of frequency bands for time encoding: $L$ [S1].

**Outputs:**
*   Deformation offsets: $\Delta \mu$ (Position, size 3), $\Delta s$ (Scale, size 3), $\Delta r$ (Rotation, size 4), $\Delta o$ (Opacity, size 1), $\Delta c$ (Spherical Harmonics, size 48) [S1].

**Data Structures:**
*   **Hash Feature Decoder:** A neural network consisting of Linear Layers interleaved with Mish activation functions and LayerNorm [S1]. It maps the high-dimensional hash signature to continuous deformation features [S1].
*   **TimeMLP:** A shallow neural module processing the temporal feature [S1].
*   **FiLM Generator:** A compact network regressing scale $\gamma(f_{time})$ and shift $\beta(f_{time})$ vectors [S1].

**Steps:**

1.  **Normalization:** Normalize the primitive's center coordinate $\mu$ to the unit cube:
    $$ \hat{\mu} = \text{normalize}(\mu) \in [0, 1]^3 $$
    [S1]

2.  **Discretization:** Discretize $\hat{\mu}$ into an integer voxel index $v$ at resolution $R$:
    $$ v = \lfloor R \cdot \hat{\mu} \rfloor $$
    [S1]

3.  **Voxel Corner Generation:** Generate the eight corner vertices $\tilde{\mu}$ of the enclosing voxel by applying binary offsets $(dx, dy, dz) \in \{0, 1\}^3$ to $v$:
    $$ \tilde{\mu}_{(dx,dy,dz)} = v + (dx, dy, dz) $$
    [S1]

4.  **Dense Hash Encoding (DHE):** For each corner vertex $\tilde{\mu}$, compute the hash signature using $k$ parallel hash functions [S1]. The integer vector is calculated as:
    $$ h_{\text{int}}(\tilde{\mu}) = (\tilde{\mu} A^\top + b) \pmod P \pmod m $$
    [S1]
    Normalize the resulting integer vector to the range $[-1, 1]^k$ to yield the dense, real-valued signature $\hat{h}(\tilde{\mu})$:
    $$ \hat{h}(\tilde{\mu}) = 2 \cdot \frac{h_{\text{int}}(\tilde{\mu})}{m} - 1 $$
    [S1]

5.  **Hash Feature Decoding:** Pass the signature $\hat{h}(\tilde{\mu})$ through the Hash Feature Decoder to synthesize vertex-specific features [S1]. The decoder consists of Linear Layers interleaved with Mish activations and LayerNorm [S1]. Let $D(\cdot)$ denote this decoder:
    $$ f_{\text{vertex}} = D(\hat{h}(\tilde{\mu})) $$
    [S1]

6.  **Trilinear Interpolation:** Perform trilinear interpolation on the decoded features from the eight grid vertices to derive the final spatial feature $f_{\text{voxel}}$ at the primitive center $\mu$ [S1]. Let $f_i$ be the feature at the $i$-th corner [S1]. The interpolated feature is:
    $$ f_{\text{voxel}} = \sum_{i=1}^{8} w_i f_i $$
    where $w_i$ are the trilinear interpolation weights derived from the fractional part of $\hat{\mu}$ [G].

7.  **Time Encoding:** Encode the timestamp $t$ using sinusoidal positional encoding with $L$ frequency bands:
    $$ \gamma(t) = \left[ t, \sin(2\pi f_1 t), \cos(2\pi f_1 t), \dots, \sin(2\pi f_L t), \cos(2\pi f_L t) \right] $$
    where $f_l = 2^{l-1}$ [S1].

8.  **Temporal Feature Extraction:** Process $\gamma(t)$ through the TimeMLP to yield the high-level temporal feature $f_{\text{time}}$:
    $$ f_{\text{time}} = \text{TimeMLP}(\gamma(t)) $$
    [S1]

9.  **FiLM Fusion:** Fuse $f_{\text{time}}$ with $f_{\text{voxel}}$ using Feature-wise Linear Modulation (FiLM) [S1].
    First, project the spatial feature into a latent space:
    $$ h_{\text{spatial}} = W_s f_{\text{voxel}} + b_s $$
    [S1]
    The FiLM generator takes $f_{\text{time}}$ as input and regresses channel-wise scale $\gamma(f_{\text{time}})$ and shift $\beta(f_{\text{time}})$ [S1]. The unified spatiotemporal feature $f_{\text{ST}}$ is computed via affine modulation:
    $$ f_{\text{ST}} = \gamma(f_{\text{time}}) \odot h_{\text{spatial}} + \beta(f_{\text{time}}) $$
    [S1]

10. **Deformation Prediction:** Feed $f_{\text{ST}}$ into the deformation network to predict the offsets $(\Delta \mu, \Delta s, \Delta r, \Delta o, \Delta c)$ [S1].

11. **Voxel Reuse:** Identify shared vertices between adjacent voxels to avoid re-computation of the hash encoding and decoding for identical spatial coordinates [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mish(x):
    return x * math.tanh(math.log(1 + math.exp(x)))

def layer_norm(x, eps=1e-5):
    mean = sum(x) / len(x)
    var = sum((xi - mean)**2 for xi in x) / len(x)
    std = math.sqrt(var + eps)
    return [(xi - mean) / std for xi in x]

def linear_layer(x, W, b):
    return [sum(W[d][s]*x[s] for s in range(len(x))) + b[d] for d in range(len(b))]

class ComputationalDeformationField:
    def __init__(self, k=128, R=256, L=10, P=10**9 + 7, m=2**16):
        self.k = k
        self.R = R
        self.L = L
        self.P = P
        self.m = m
        # Hash parameters A: [k, 3], b: [k]
        self.A = [[random.randint(0, m-1) for _ in range(3)] for _ in range(k)]
        self.b = [random.randint(0, m-1) for _ in range(k)]
        # [G] Placeholder weights for neural modules; in practice initialized via backprop
        self.W_s = [[1.0 if i==j else 0.0 for j in range(64)] for i in range(64)]
        self.b_s = [0.0] * 64
        self.feature_cache = {}

    def dense_hash_encode(self, coords):
        # coords: list of 3-vectors
        h_int = []
        for c in coords:
            row = []
            for j in range(self.k):
                val = sum(c[d] * self.A[j][d] for d in range(3)) + self.b[j]
                row.append((val % self.P) % self.m)
            h_int.append(row)
        # Normalize to [-1, 1]
        return [[2.0 * h / self.m - 1.0 for h in row] for row in h_int]

    def trilinear_interpolate(self, features, frac):
        # features: list of 8 vectors, frac: 3-vector in [0,1)
        x, y, z = frac
        weights = [
            (1-x)*(1-y)*(1-z), x*(1-y)*(1-z),
            (1-x)*y*(1-z), x*y*(1-z),
            (1-x)*(1-y)*z, x*(1-y)*z,
            (1-x)*y*z, x*y*z
        ]
        # Sum weighted features
        result = [0.0] * len(features[0])
        for i, w in enumerate(weights):
            for d in range(len(features[0])):
                result[d] += w * features[i][d]
        return result

    def forward(self, mu, t):
        # [G] Assume mu is already normalized to [0,1]^3 per step 1
        mu_hat = mu
        v = [math.floor(self.R * c) for c in mu_hat]

        # Generate 8 corners
        corners = []
        for dx in [0, 1]:
            for dy in [0, 1]:
                for dz in [0, 1]:
                    corners.append([v[0]+dx, v[1]+dy, v[2]+dz])

        # Voxel Reuse: cache by corner coordinate
        vertex_features = []
        for corner in corners:
            if corner not in self.feature_cache:
                h_sig = self.dense_hash_encode([corner])[0]
                # [G] hash_decoder(h_sig) would apply Linear->Mish->LayerNorm
                vertex_features.append(h_sig) # Placeholder for decoder output
                self.feature_cache[corner] = h_sig
            else:
                vertex_features.append(self.feature_cache[corner])

        # Trilinear interpolation
        frac = [mu_hat[d] - v[d] / self.R for d in range(3)]
        f_voxel = self.trilinear_interpolate(vertex_features, frac)

        # Time encoding
        freq_bands = [2**(l-1) for l in range(1, self.L+1)]
        gamma_t = [t] + [math.sin(2*math.pi*f*t) for f in freq_bands] + [math.cos(2*math.pi*f*t) for f in freq_bands]
        # [G] time_mlp(gamma_t) would process gamma_t
        f_time = gamma_t # Placeholder for MLP output

        # FiLM Fusion
        # [G] h_spatial = W_s @ f_voxel + b_s
        h_spatial = [sum(self.W_s[d][s]*f_voxel[s] for s in range(64)) + self.b_s[d] for d in range(64)]
        # [G] film_gen(f_time) -> gamma_f, beta_f
        gamma_f = [1.0]*64
        beta_f = [0.0]*64
        f_ST = [gamma_f[d]*h_spatial[d] + beta_f[d] for d in range(64)]

        # Deformation prediction
        # [G] deform_net(f_ST) -> offsets
        offsets = [0.0]*59 # Placeholder for output sizes: 3+3+4+1+48
        return offsets
```

**Parameters:**
*   $k=128$: The number of parallel hash functions, set to 128 to produce full signatures with zero exact duplicates in the $N^{3D}$V query domain [S1].
*   Resolution Levels: The voxel grid hierarchy comprises only 4 to 5 resolution levels, compared to typical 16 levels in prior works [S1].
*   $P$: A large prime number used in the hash modulo operation [S1].
*   $m$: The modulo basis for the hash operation [S1].
*   $L$: The number of frequency bands for sinusoidal time encoding [S1].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** The design avoids resolving arbitrary hash collisions explicitly [S1]. Instead, the Hash Feature Decoder learns a joint mapping from high-dimensional signatures to continuous deformation features [S1]. Exact signature collisions are rare with $k=128$, and in the $N^{3D}$V query domain, full signatures produced zero exact duplicates across all queried voxel-corner coordinate sets [S1].

## Operating characteristics
*   **Memory Footprint:** Significantly reduced compared to prior works using deep hash grid hierarchies (e.g., 16 levels) [S1]. By using only 4-5 resolution levels and replacing explicit hash tables with a neural decoder, CDF minimizes storage overhead [S1].
*   **Computational Efficiency:** The Hash Feature Decoder synthesizes features on-the-fly, eliminating the memory bottleneck of explicit storage [S1]. Voxel reuse further optimizes computation by avoiding re-computation for shared vertices [S1].
*   **Representational Capacity:** The collision-resilient DHE multi-hash construction and the non-linear mapping of the Hash Feature Decoder provide a favorable balance between storage efficiency, computational fidelity, and representational capacity [S1].
*   **Scalability:** The method is designed for dynamic 4D scenes, scaling with the number of Gaussian primitives and the complexity of the deformation field [S1].

## Background
The Computational Deformation Field (CDF) was introduced in the CC-4DGS framework, which stands for Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting [S1]. The method was developed to address the substantial memory overhead incurred by dynamic 3D Gaussian Splatting when using learnable multi-resolution hash grids for deformation features [S1]. Inspired by the philosophy of learnable hash-table-free designs, CDF replaces these grids with a compact neural function that generates features at query time [S1]. The work was published in IEEE Transactions on Visualization and Computer Graphics in 2026 [S1].

## Sources
[S1] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
