# ActiveNeRF Model Architecture

Also called: ActiveNeRF MLP structure, Uncertainty-aware NeRF network

## Overview
ActiveNeRF extends the standard NeRF architecture by predicting not only volume density and view-dependent color but also a prediction variance (uncertainty) for each sampled point [S1]. This modification allows the rendering pipeline to weigh contributions based on the model's confidence, facilitating active view selection strategies where new camera poses are chosen to minimize uncertainty in poorly observed regions [S1]. Unlike sibling architectures that modify input spaces or use explicit primitives, ActiveNeRF retains the coordinate-based implicit representation but augments the output space with a scalar uncertainty field [S1].

## How it works
The model is a multi-layer perceptron (MLP) that maps 3D spatial coordinates and viewing directions to density, color, and variance [S1].

**Inputs and Outputs**
*   **Inputs:** 3D position $\mathbf{x} = (x, y, z)$ and viewing direction $\mathbf{d} = (d_x, d_y, d_z)$ [S1].
*   **Outputs:** Volume density $\sigma \in \mathbb{R}$, RGB color $\mathbf{c} \in \mathbb{R}^3$, and prediction variance $\nu \in \mathbb{R}$ [S1].

**Data Structures and Layout**
The network processes encoded 3D coordinates through an 8-layer fully connected MLP with a residual connection applied to the 4th layer [S1]. A single FC layer predicts volume density $\sigma$ from the MLP output [S1]. An additional FC layer with a softplus activation function predicts variance $\nu$ from the same MLP output [S1]. The MLP output (latent feature) is concatenated with encoded viewing directions, then passed through a final FC layer to predict RGB color $\mathbf{c}$ [S1].

**Positional Encoding**
The positional encoding function $\gamma(p)$ maps a scalar input $p$ to a vector of sinusoidal frequencies [S1]:
$$
\gamma(p) = (\sin(2^0\pi p), \cos(2^0\pi p), \dots, \sin(2^{L-1}\pi p), \cos(2^{L-1}\pi p))
$$
where $L$ is the number of frequency bands [S1]. Separate encoding functions are applied to coordinates and directions [S1].

**Parameters**
*   $L=10$: Number of frequency bands for 3D coordinates $\mathbf{x}$ [S1].
*   $L=4$: Number of frequency bands for viewing directions $\mathbf{d}$ [S1].

**Algorithm Steps**
1. Encode the 3D coordinates $\mathbf{x}$ using $\gamma$ with $L=10$ [S1].
2. Encode the viewing direction $\mathbf{d}$ using $\gamma$ with $L=4$ [S1].
3. Pass the encoded coordinates through the 8-layer MLP encoder [S1].
4. Apply a residual connection at the 4th layer by adding the input of the 4th layer to its output [S1].
5. Let $\mathbf{z}$ be the output of the 8th layer [S1].
6. Compute volume density: $\sigma = \text{FC}_{\sigma}(\mathbf{z})$ [S1].
7. Compute variance: $\nu = \text{softplus}(\text{FC}_{\nu}(\mathbf{z}))$ [S1].
8. Concatenate the latent feature $\mathbf{z}$ with the encoded viewing direction $\gamma(\mathbf{d})$ to form $\mathbf{z}_{\text{concat}} = [\mathbf{z}, \gamma(\mathbf{d})]$ [S1].
9. Compute color: $\mathbf{c} = \text{FC}_{\mathbf{c}}(\mathbf{z}_{\text{concat}})$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class ActiveNeRF:
    def __init__(self, feature_dim=256):
        # 8-layer feature encoder
        self.fc1 = Linear(60, feature_dim)
        self.fc2 = Linear(feature_dim, feature_dim)
        self.fc3 = Linear(feature_dim, feature_dim)
        self.fc4 = Linear(feature_dim, feature_dim)
        self.fc5 = Linear(feature_dim, feature_dim)
        self.fc6 = Linear(feature_dim, feature_dim)
        self.fc7 = Linear(feature_dim, feature_dim)
        self.fc8 = Linear(feature_dim, feature_dim)
        
        # Output heads
        self.fc_sigma = Linear(feature_dim, 1)
        self.fc_var = Linear(feature_dim, 1)
        self.fc_color = Linear(feature_dim + 24, 3)

    def positional_encoding(self, x, L):
        freq_bands = [2**i for i in range(L)]
        scaled = x * pi * freq_bands
        return concat(sin(scaled), cos(scaled))

    def forward(self, x, d):
        # 1. Encode coordinates (L=10)
        x_enc = self.positional_encoding(x, 10)
        
        # 2. Encode directions (L=4)
        d_enc = self.positional_encoding(d, 4)
        
        # 3. Process through 8-layer MLP with residual on layer 4
        h = relu(self.fc1(x_enc))
        h = relu(self.fc2(h))
        h = relu(self.fc3(h))
        h4_in = h
        h = relu(self.fc4(h))
        h = h + h4_in  # Residual connection on 4th layer
        h = relu(self.fc5(h))
        h = relu(self.fc6(h))
        h = relu(self.fc7(h))
        h = relu(self.fc8(h))
        
        # 4. Predict density
        sigma = self.fc_sigma(h)
        
        # 5. Predict variance with softplus
        variance = softplus(self.fc_var(h))
        
        # 6. Predict color
        z_concat = concat(h, d_enc)
        color = self.fc_color(z_concat)
        
        return sigma, color, variance
```

**Edge Cases and Pitfalls**
*   **Variance Positivity:** The variance output must be non-negative [S1]. The source specifies using a softplus activation function for the variance head to ensure this [S1].
*   **Residual Connection:** The residual connection is explicitly applied only to the 4th layer of the 8-layer encoder [S1].
*   **Encoding Separation:** Coordinates and directions are encoded separately with different numbers of bands ($L=10$ vs $L=4$) before being processed by their respective branches [S1].

## Subtopics

### Uncertainty and Reliability
General approaches to estimating uncertainty in NeRFs, including Bayesian methods and ensemble techniques. ActiveNeRF is a specific instance using a single network with a variance output. [Uncertainty and Reliability](14487-uncertainty-and-reliability.md)

### Active View Selection
Strategies for choosing new camera poses based on the predicted uncertainty. ActiveNeRF uses its variance output to guide this selection process [S1]. [Sparse View and Few-Shot Optimization](14428-sparse-view-and-few-shot-optimization.md)

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** The model is trained on a single RTX 2080 Ti GPU with a batch size of 1024 rays [S1].
*   **Strengths:** Provides a per-point uncertainty estimate that can be used for active learning and view selection, potentially improving reconstruction quality in sparse-view scenarios [S1].
*   **Limitations:** Not given in the sources.

## Background
ActiveNeRF was introduced in the paper "ActiveNeRF: Learning Where to See with Uncertainty Estimation" [S1]. It builds upon the original NeRF architecture [G] by incorporating uncertainty estimation to facilitate active view synthesis [S1].

## Sources
[S1] ActiveNeRF: Learning Where to See with Uncertainty Estimation, https://link.springer.com/chapter/10.1007/978-3-031-19827-4_14, fetched 2026-10-28
