# ActiveNeRF Model Architecture

Also called: ActiveNeRF MLP structure, Uncertainty-aware NeRF network

## Overview
ActiveNeRF extends the standard NeRF architecture by predicting volume density, view-dependent color, and a prediction variance for each sampled point [S1]. This modification augments the output space with a scalar uncertainty field while retaining the coordinate-based implicit representation [S1]. Unlike sibling architectures that modify input spaces or use explicit primitives, ActiveNeRF focuses on output space extension for uncertainty estimation [S1].

## How it works
**Inputs and Outputs**
The model takes a 3D spatial position $\mathbf{x} = (x, y, z)$ and a viewing direction $\mathbf{d} = (d_x, d_y, d_z)$ as inputs [S1]. It outputs a volume density $\sigma \in \mathbb{R}$, an RGB color $\mathbf{c} \in \mathbb{R}^3$, and a prediction variance $\nu \in \mathbb{R}$ [S1].

**Data Structures and Layout**
The network processes encoded 3D coordinates through an 8-layer fully connected MLP with a residual connection applied to the 4th layer [S1]. A single fully connected layer predicts volume density $\sigma$ from the MLP output [S1]. An additional fully connected layer with a softplus activation function predicts variance $\nu$ from the same MLP output [S1]. The MLP output (latent feature) is concatenated with encoded viewing directions, then passed through a final fully connected layer to predict RGB color $\mathbf{c}$ [S1].

**Numbered Steps**
1. Encode the 3D coordinates $\mathbf{x}$ using $\gamma$ with $L=10$ [S1].
2. Encode the viewing direction $\mathbf{d}$ using $\gamma$ with $L=4$ [S1].
3. Pass the encoded coordinates through the 8-layer MLP encoder [S1].
4. Apply a residual connection at the 4th layer by adding the input of the 4th layer to its output [S1].
5. Let $\mathbf{z}$ denote the latent feature output of the 8-layer MLP [S1].
6. Compute volume density: $\sigma = \text{FC}_{\sigma}(\mathbf{z})$ [S1].
7. Compute variance: $\nu = \text{softplus}(\text{FC}_{\nu}(\mathbf{z}))$ [S1].
8. Concatenate the latent feature $\mathbf{z}$ with the encoded viewing direction $\gamma(\mathbf{d})$ to form $\mathbf{z}_{\text{concat}} = [\mathbf{z}, \gamma(\mathbf{d})]$ [S1].
9. Compute color: $\mathbf{c} = \text{FC}_{\mathbf{c}}(\mathbf{z}_{\text{concat}})$ [S1].

**Formulas**
The positional encoding function $\gamma(p)$ maps a scalar input $p$ to a vector of sinusoidal frequencies [S1]:
$$
\gamma(p) = (\sin(2^0\pi p), \cos(2^0\pi p), \dots, \sin(2^{L-1}\pi p), \cos(2^{L-1}\pi p))
$$
where $L$ is the number of frequency bands [S1].

**Parameters**
*   $L=10$: Number of frequency bands for 3D coordinates $\mathbf{x}$ [S1].
*   $L=4$: Number of frequency bands for viewing directions $\mathbf{d}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu(x):
    return max(0.0, x)

def softplus(x):
    return math.log(1.0 + math.exp(x))

def vec_add(a, b):
    return [a[i] + b[i] for i in range(len(a))]

def vec_concat(a, b):
    return a + b

class Linear:
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features
        self.W = [0.0] * (in_features * out_features)
        self.b = [0.0] * out_features

    def forward(self, x):
        out = [0.0] * self.out_features
        for i in range(self.out_features):
            s = self.b[i]
            for j in range(self.in_features):
                s += self.W[i * self.in_features + j] * x[j]
            out[i] = s
        return out

class ActiveNeRF:
    def __init__(self, feature_dim=256):
        self.fc1 = Linear(60, feature_dim)
        self.fc2 = Linear(feature_dim, feature_dim)
        self.fc3 = Linear(feature_dim, feature_dim)
        self.fc4 = Linear(feature_dim, feature_dim)
        self.fc5 = Linear(feature_dim, feature_dim)
        self.fc6 = Linear(feature_dim, feature_dim)
        self.fc7 = Linear(feature_dim, feature_dim)
        self.fc8 = Linear(feature_dim, feature_dim)
        self.fc_sigma = Linear(feature_dim, 1)
        self.fc_var = Linear(feature_dim, 1)
        self.fc_color = Linear(feature_dim + 24, 3)

    def positional_encoding(self, x, L):
        out = []
        for coord in x:
            for i in range(L):
                freq = 2**i * math.pi * coord
                out.append(math.sin(freq))
                out.append(math.cos(freq))
        return out

    def forward(self, x, d):
        x_enc = self.positional_encoding(x, 10)
        d_enc = self.positional_encoding(d, 4)
        h = relu(self.fc1.forward(x_enc))
        h = relu(self.fc2.forward(h))
        h = relu(self.fc3.forward(h))
        h4_in = h
        h = relu(self.fc4.forward(h))
        h = vec_add(h, h4_in)
        h = relu(self.fc5.forward(h))
        h = relu(self.fc6.forward(h))
        h = relu(self.fc7.forward(h))
        h = relu(self.fc8.forward(h))
        sigma = self.fc_sigma.forward(h)
        variance = softplus(self.fc_var.forward(h))
        z_concat = vec_concat(h, d_enc)
        color = self.fc_color.forward(z_concat)
        return sigma, color, variance
```

**Edge Cases and Pitfalls**
*   **Variance Positivity:** The variance output must be non-negative [S1]. The source specifies using a softplus activation function for the variance head to ensure this [S1].
*   **Residual Connection:** The residual connection is explicitly applied only to the 4th layer of the 8-layer encoder [S1].
*   **Encoding Separation:** Coordinates and directions are encoded separately with different numbers of bands ($L=10$ vs $L=4$) before being processed by their respective branches [S1].

## Subtopics

### Active View Selection
This configuration enables uncertainty-aware rendering, where the predicted variance indicates model confidence at each sampled point [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** The model is trained on a single RTX 2080 Ti GPU with a batch size of 1024 rays [S1].
*   **Strengths:** Provides a per-point uncertainty estimate that can be used for active learning and view selection, potentially improving reconstruction quality in sparse-view scenarios [S1].
*   **Limitations:** Not given in the sources.

## Background
ActiveNeRF was introduced in the paper "ActiveNeRF: Learning Where to See with Uncertainty Estimation" [S1]. It builds upon the original NeRF architecture [G] by incorporating uncertainty estimation to facilitate active view synthesis [S1].

## Sources
[S1] ActiveNeRF: Learning Where to See with Uncertainty Estimation, https://link.springer.com/chapter/10.1007/978-3-031-19827-4_14, fetched 2026-10-28
