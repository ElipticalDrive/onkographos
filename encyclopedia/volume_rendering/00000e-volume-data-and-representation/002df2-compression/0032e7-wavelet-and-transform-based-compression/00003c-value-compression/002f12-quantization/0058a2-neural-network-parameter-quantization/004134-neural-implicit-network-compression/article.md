# Neural Implicit Network Compression

Also called: Coordinate-based MLP Compression, NeurComp, SIREN-based INR Compression

## Overview
Neural Implicit Network Compression (NeurComp) is a method for compressing scientific volumetric data by training a coordinate-based Multi-Layer Perceptron (MLP) to map 3D spatial coordinates directly to field values [S2, unofficial]. It solves the problem of high storage and I/O costs associated with traditional lossy compressors (e.g., SZ, ZFP) by providing a compact, queryable representation that serves as both storage and a data source [S2, unofficial]. Unlike sibling methods that may use differentiable quantization [10195-differentiable-quantization-for-neural-fields.md] or global quantization schemes [15134-global-quantization.md], NeurComp specifically targets scientific volumes using SIREN architectures with residual connections and k-means weight quantization [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volumetric dataset $V$ defined on a 3D grid of resolution $N \times N \times N$ (e.g., $512^3$).
*   **Output:** A quantized neural network model (weights and biases) that approximates the field values.

**Data Structures:**
The core data structure is a SIREN (Sinusoidal Representation Network) MLP with residual connections.
*   **Architecture:** A sequence of linear layers with sinusoidal activation functions. Residual connections are added between layers.
*   **Weight Quantization:** Weights are quantized to 9 bits using k-means clustering [S2, unofficial].
*   **Encoding:** The method relies on the SIREN architecture's ability to represent high-frequency details without explicit positional encoding, though this contributes to optimization difficulty [S1].

**Steps:**
1.  **Sampling:** Sample a set of 3D coordinates $\{(x_j, y_j, z_j)\}$ from the volume grid.
2.  **Forward Pass:** For each coordinate, compute the field value $v_j$ using the network $f_\theta$:
    $$ v_j = f_\theta(x_j, y_j, z_j) $$
    The SIREN layers typically use activations of the form $\sin(\omega_0 W x + b)$, where $\omega_0$ is a frequency parameter [S2, unofficial].
3.  **Training:** Optimize the network parameters $\theta$ to minimize the reconstruction error between predicted values and ground truth samples.
    *   *Optional:* Add a gradient regularization term to improve isosurface fidelity. This may result in a slight reduction in PSNR [S2, unofficial].
4.  **Quantization:** Apply k-means clustering to the trained network weights to quantize them to 9 bits [S2, unofficial].
5.  **Storage:** Store the quantized weights. The network serves as the compressed volume.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from sklearn.cluster import KMeans

def sine_activation(x, omega_0=30.0):
    """SIREN activation function."""
    return np.sin(omega_0 * x)

class SIRENLayer:
    def __init__(self, in_features, out_features, omega_0=30.0):
        self.in_features = in_features
        self.out_features = out_features
        self.omega_0 = omega_0
        # Initialize weights using SIREN initialization scheme
        # w_max = 6 / sqrt(in_features / 3)
        limit = 6.0 / np.sqrt(in_features / 3.0)
        self.W = np.random.uniform(-limit, limit, (in_features, out_features))
        self.b = np.zeros(out_features)

    def forward(self, x):
        # Linear transformation
        z = np.dot(x, self.W) + self.b
        # Sinusoidal activation
        return sine_activation(z, self.omega_0)

class NeurComp:
    def __init__(self, input_dim=3, hidden_dim=256, num_layers=8, output_dim=1):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        # Build network with residual connections
        self.layers = []
        # Input layer
        self.layers.append(SIRENLayer(input_dim, hidden_dim))
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(SIRENLayer(hidden_dim, hidden_dim))
        # Output layer
        self.layers.append(SIRENLayer(hidden_dim, output_dim))

    def forward(self, x):
        """
        Forward pass with residual connections.
        x: (N, 3) coordinates
        """
        out = x
        for i, layer in enumerate(self.layers):
            h = layer.forward(out)
            # Apply residual connection for hidden layers
            if i < len(self.layers) - 1:
                out = h + out # Residual connection
            else:
                out = h
        return out

    def train(self, coordinates, targets, epochs=1000, lr=1e-4):
        """
        Train the network using gradient descent.
        coordinates: (N, 3)
        targets: (N, 1)
        """
        # Placeholder for actual training loop using an optimizer like Adam
        # Loss = MSE(predictions, targets)
        # Optional: Add gradient regularization term
        pass

    def quantize(self, bits=9):
        """
        Quantize weights using k-means clustering.
        """
        # Flatten all weights
        all_weights = []
        for layer in self.layers:
            all_weights.extend(layer.W.flatten())
        
        # Determine number of clusters for 9-bit quantization
        # 9 bits -> 2^9 = 512 clusters
        n_clusters = 2 ** bits
        
        # Perform k-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        kmeans.fit(np.array(all_weights).reshape(-1, 1))
        
        # Replace weights with cluster centers
        # Note: This is a simplified representation. 
        # In practice, each weight tensor is quantized independently or jointly.
        for layer in self.layers:
            flat_w = layer.W.flatten()
            labels = kmeans.predict(flat_w.reshape(-1, 1))
            centers = kmeans.cluster_centers_[labels].flatten()
            layer.W = centers.reshape(layer.W.shape)
            
        return self.layers

# Example Usage
# volume_data = load_volume("rayleigh_taylor.dat")
# coords, targets = sample_volume(volume_data, resolution=512)
# model = NeurComp(input_dim=3, hidden_dim=256, num_layers=8)
# model.train(coords, targets)
# quantized_model = model.quantize(bits=9)
```

**Parameters:**
*   **Hidden Dimension:** 256 neurons per block is typical [S1].
*   **Number of Layers/Blocks:** 8 residual blocks are used in standard configurations [S1].
*   **Quantization Bits:** 9 bits [S2, unofficial].
*   **Training Hardware:** V100 GPU [S2, unofficial] or NVIDIA RTX 3090 [S1].
*   **Training Time:** Hours per volume [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Optimization Difficulty:** Optimizing larger networks (300-1000 neurons per block) is exceedingly difficult, partly due to the lack of input encoding [S1].
*   **Rendering Speed:** The method cannot render interactively from the volume [S2, unofficial].
*   **Dynamic Range:** Low-dynamic-range versions of data may produce lower reconstruction quality [S1].

## Subtopics

### [Time-varying INR compression via Laplacian pyramid](10432-time-varying-inr-compression-via-laplacian-pyramid.md)
This method compresses time-varying volumetric datasets by decomposing the 4D space-time domain into a Laplacian pyramid and representing each spatial block at each scale with a separate Implicit Neural Representation (INR). It sets itself apart from centralized INR approaches like [Neural Implicit Network Compression](10414-neural-implicit-network-compression.md) by trading a single global model for multiple local models, which significantly accelerates decoding speeds.

### [Variational Compression of Implicit Neural Representations (VC-INR)](19769-variational-compression-of-implicit-neural-representations-v.md)
VC-INR is a modality-agnostic neural compression algorithm that compresses data by parameterizing it as an Implicit Neural Representation (INR) and applying non-linear transform coding to its compact latent representation. It bridges the gap between latent coding and sparsity by using a soft gating mechanism to specialize a shared INR network for each data item, allowing the use of deep entropy coding without explicit quantization steps in the forward pass during inference. Unlike conventional neural compression which relies on modality-specific analysis/synthesis transforms, VC-INR operates in a modality-agnostic space, outperforming prior INR-based methods and established codecs like MP3 and HEVC on various datasets.

### MVNet
MVNet is a method for compressing multivariate data by formulating it as multi-task learning, using a Residual SIREN with a v-dimensional output layer sharing intermediate parameters across variables [S2, unofficial].
*   **Steps:**
    1.  Use a Residual SIREN with a v-dimensional output layer (v = number of physical variables).
    2.  Share all intermediate parameters across variables.
*   **Performance:** On a 100-variable climate dataset (1568 MB), MVNet achieved 49.68 dB PSNR at 1298:1 compression [S2, unofficial].
*   **Comparison:** Outperforms TTHRESH (48.62 dB at 343:1) and preserves inter-variable statistical dependencies (Pearson correlation and mutual information) better than traditional compressors [S2, unofficial].
*   **Pitfall:** Only tested on static datasets [S2, unofficial].

### KD-INR
KD-INR is a two-stage pipeline for compressing time-varying data: first compressing each timestep independently with a small INR, then merging all per-timestep teacher models into a single student via offline knowledge distillation [S2, unofficial].
*   **Steps:**
    1.  **Stage 1:** Compress each timestep independently with a small INR with bottleneck layers. Use entropy-based adaptive sampling to concentrate training on high-information blocks.
    2.  **Stage 2:** Merge all per-timestep teacher models into a single student via offline knowledge distillation (O(n) procedure).
*   **Performance:** On time-varying datasets up to 23.44 GB (argon bubble, 150 timesteps), KD-INR outperformed CoordNet, NeurComp, and SIREN at compression ratios from 733 to 10,000 [S2, unofficial].
*   **Training Time:** 1–6 minutes per timestep on a single GPU [S2, unofficial].

## Operating characteristics
*   **Compression Ratio:** On scalar fields up to $512^3$, NeurComp outperformed tensor decomposition (TTHRESH) at high compression ratios. For example, it achieved 47.9 dB PSNR at 545:1 compression on the Rayleigh-Taylor dataset [S2, unofficial].
*   **Training Time:** Training requires hours per volume on a V100 GPU [S2, unofficial]. A 256x8 NeurComp network achieves comparable reconstruction quality to fixed-sized networks but requires significantly more training time [S1].
*   **Rendering Speed:** The method cannot render interactively from the volume [S2, unofficial].
*   **Strengths:** Provides a compact, queryable representation that serves as both storage and a data source [S2, unofficial]. Outperforms traditional compressors like TTHRESH at high compression ratios [S2, unofficial].
*   **Limitations:** High training time [S2, unofficial]. Optimization of larger networks is difficult [S1]. No interactive rendering [S2, unofficial].

## Background
NeurComp is the first INR compression method for scientific volumes [S2, unofficial]. It uses a coordinate-based SIREN MLP with residual connections and 9-bit weight quantization via k-means clustering [S2, unofficial]. The method was introduced in the paper referenced as [S2, unofficial].

## Sources
[S1] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
