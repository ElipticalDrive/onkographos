# Single MLP SDF

Also called: MLP SDF, SDF decoder, Single MLP

## Overview
Single MLP SDF is a coordinate-based neural implicit representation that parameterizes a signed distance field (SDF) using a single Multi-Layer Perceptron (MLP) $f_\theta$ [S2]. It solves the problem of representing continuous 3D geometry without voxelization or explicit mesh extraction by mapping 3D coordinates directly to distance values [S2]. Unlike hierarchical grid-based methods (e.g., [HIGS](21357-single-mlp-implicit-function.md)) that rely on learned feature grids, this method relies entirely on the MLP's capacity to approximate the distance function, often augmented with fixed positional encoding [S2]. It is distinct from [Ray Marching with Neural SDF](2409-ray-marching-with-neural-sdf.md) in that it specifically denotes the *decoder architecture* (a single MLP) rather than the rendering pipeline, and from [Implicit Neural Representation (INR)](19545-implicit-neural-representation-inr.md) by its specific application to SDFs using a single-layer network structure [S1, unofficial][S2].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D point $\mathbf{x} \in \mathbb{R}^3$ [S2].
*   **Output:** A scalar signed distance value $\hat{s} \in \mathbb{R}$ [S2].

**Data Structures**
*   **MLP Parameters $\theta$:** A single set of weights and biases for the decoder network. The network is a single-layer MLP (one hidden layer) with a hidden dimension of 64 [S1, unofficial].
*   **Positional Encoding $\gamma(\mathbf{x})$:** A fixed mapping that transforms the input coordinate $\mathbf{x}$ into a higher-dimensional space to increase the network's expressiveness [S2]. Implemented as concatenated sine and cosine functions at geometrically spaced frequencies [G].

**Algorithm**
1.  **Positional Encoding:** Compute the encoded representation $\gamma(\mathbf{x})$ of the input point $\mathbf{x}$ [S2].
2.  **MLP Forward Pass:** Pass $\gamma(\mathbf{x})$ through the single-layer MLP $f_\theta$ to compute the predicted SDF value $\hat{s}$ [S2].

**Formula**
The computation is defined as [S2]:
$$ \hat{s} = f_\theta(\gamma(\mathbf{x})) $$
where:
*   $\hat{s}$ is the predicted SDF value [S2].
*   $f_\theta$ is the single-layer MLP parameterized by $\theta$ [S2].
*   $\gamma(\mathbf{x})$ is the fixed positional encoding of point $\mathbf{x}$ [S2].

**Parameters**
*   **Hidden Dimension:** 64 [S1, unofficial].
*   **Learning Rate:** $10^{-3}$ [S1, unofficial].
*   **Total Epochs:** 1200 [S1, unofficial].
*   **Coarse-to-Fine Threshold:** Fine level features activated after 200 epochs [S1, unofficial].
*   **Dataset:** 6 scenes from Replica [S1, unofficial].
*   **Views per Scene:** 128 simulated views with ground truth poses [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Domain Boundaries:** Points outside the training domain may produce unbounded distances; coordinates are typically normalized to $[-1, 1]^3$ before encoding [G].
*   **Precision:** Fixed positional encoding can cause high-frequency oscillations if the number of frequencies is mismatched to the scene scale; standard practice uses 10 frequencies [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class SingleMLPSDF:
    def __init__(self, hidden_dim=64, num_frequencies=10):
        """
        Single-layer MLP for SDF prediction.
        Weights initialized to zeros; in practice, Xavier/He initialization is used [G].
        """
        self.hidden_dim = hidden_dim
        self.num_frequencies = num_frequencies
        # Input dimension for PE: 3 * 2 * num_frequencies
        pe_dim = 3 * 2 * num_frequencies
        # Initialize weights and biases
        self.W1 = np.zeros((pe_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.zeros((hidden_dim, 1))
        self.b2 = np.zeros(1)

    def positional_encoding(self, x):
        """
        Fixed positional encoding gamma(x) [G].
        Maps x in R^3 to higher dimensional space using sin/cos at powers of 2.
        x: (N, 3)
        Returns: (N, 3 * 2 * num_frequencies)
        """
        # x shape: (N, 3)
        # frequencies: 2^0, 2^1, ..., 2^(num_frequencies-1)
        freq_bands = 2.0 ** np.arange(self.num_frequencies)  # (num_frequencies,)
        # Expand dims for broadcasting: (1, 1, num_frequencies)
        freq_bands = freq_bands.reshape(1, 1, -1)
        # Scale x: (N, 3, 1) * (1, 1, num_frequencies) -> (N, 3, num_frequencies)
        scaled_x = x[:, :, np.newaxis] * freq_bands
        # Concatenate sin and cos along last axis
        pe = np.concatenate([np.sin(scaled_x), np.cos(scaled_x)], axis=-1)
        # Flatten spatial and frequency dims: (N, 3 * 2 * num_frequencies)
        return pe.reshape(x.shape[0], -1)

    def forward(self, x):
        """
        Computes the SDF value for point x.
        x: numpy array of shape (N, 3)
        Returns: numpy array of shape (N,)
        """
        # 1. Positional Encoding
        x_enc = self.positional_encoding(x)

        # 2. First Layer (Hidden)
        z = np.dot(x_enc, self.W1) + self.b1

        # Activation: Sine is standard for SDFs [G]
        a = np.sin(z)

        # 3. Second Layer (Output)
        s = np.dot(a, self.W2) + self.b2

        return s.squeeze()

    def __call__(self, x):
        return self.forward(x)
```

**Training Procedure**
The method is trained offline using a joint optimization strategy [S1, unofficial].
1.  **Dataset Compilation:** Compile an offline training dataset using six scenes from the Replica dataset [S1, unofficial].
2.  **View Simulation:** Randomly simulate 128 camera views with ground truth poses for each scene [S1, unofficial].
3.  **Optimization Setup:** Use the Adam optimizer with a learning rate of $10^{-3}$ [S1, unofficial]. Train for a total of 1200 epochs [S1, unofficial]. Use the SDF loss defined in Problem 1 of the source [S1, unofficial].
4.  **Coarse-to-Fine Strategy:** Activate all fine-level features after 200 epochs [S1, unofficial].
5.  **Finalization:** After training, discard any associated grid features and save only the decoder parameters $\theta$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Inference is $O(1)$ with respect to spatial resolution, but depends on the MLP depth and width [G]. For a single-layer MLP with hidden dimension 64, the cost is low per query [S1, unofficial][G].
*   **Memory Complexity:** $O(D^2)$ where $D$ is the hidden dimension (64) [G]. It stores only the MLP weights, resulting in a very low memory footprint compared to dense grids [S1, unofficial][S2].
*   **Strengths:** Resolution-independent representation; compact storage (only $\theta$ is saved) [S1, unofficial][S2]; simple architecture [S1, unofficial].

## Background
The Single MLP SDF approach originates from the use of coordinate-based neural networks for implicit surface reconstruction [S2]. It was popularized by the introduction of positional encoding for novel view synthesis [S2]. The specific configuration of a single-layer MLP with hidden dimension 64 for SDF decoding is detailed in the HIGS paper [S1, unofficial]. The use of fixed positional encoding $\gamma(\mathbf{x})$ to map coordinates to a higher-dimensional space is a standard technique in neural implicit representations [S2].

## Sources
[S1] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
[S2] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26
