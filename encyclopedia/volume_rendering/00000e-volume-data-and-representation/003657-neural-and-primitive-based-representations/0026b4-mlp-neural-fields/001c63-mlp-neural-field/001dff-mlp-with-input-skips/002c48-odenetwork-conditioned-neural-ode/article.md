# ODENetwork (Conditioned Neural ODE)

Also called: Neural ODE with Skip Connections

## Overview
ODENetwork is a multi-layer perceptron that computes the time derivative of a latent state vector, conditioned on spatial voxel embeddings and a scalar time parameter [S1, unofficial]. It builds on [MLP with Input Skips](1643-mlp-with-input-skips.md) by integrating conditional inputs directly into the network's forward pass, serving as the core integrator in continuous flow-based generative models [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** $z$ (latent state vector, dimension $d_{latent}$), $v$ (voxel embedding vector, dimension $d_{voxel}$), $t$ (scalar time parameter) [S1, unofficial].
- **Output:** $z_{out}$ (computed derivative of the latent state, same dimension as $z$) [S1, unofficial].

**Data Structures:**
- **Latent State ($z$):** A vector of size $d_{latent}$ [S1, unofficial].
- **Voxel Embedding ($v$):** A vector of size $d_{voxel}$, retrieved from a learned grid embedding table [S1, unofficial].
- **Skip Layers:** A list of integer indices indicating which layers receive the concatenated conditional inputs [S1, unofficial].

**Numbered Steps:**
1. Initialize the current hidden state $h_0 = z$ [S1, unofficial].
2. Iterate through each layer $i$ from $0$ to $L-1$ [S1, unofficial].
3. If $i \in skip\_layers$, concatenate $z$, $v$, and $t$ along the feature dimension to form a vector of size $d_{latent}+d_{voxel}+1$ [S1, unofficial].
4. Pass the input through the linear layer $\text{Linear}_i$ [S1, unofficial].
5. Apply ReLU activation after each linear layer except the last, which uses Tanh [S1, unofficial].

**Formulas:**
For layers $i \in skip\_layers$:
$$ z_{i+1} = \text{ReLU}(\text{Linear}_i(\text{Concat}(z, v, t))) $$
For layers $i \notin skip\_layers$ (where $i < L-1$):
$$ z_{i+1} = \text{ReLU}(\text{Linear}_i(z_i)) $$
Output layer ($i = L-1$):
$$ z_{out} = \tanh(\text{Linear}_{L-1}(z_{L-1})) $$

**Parameters:**
- $d_{latent}$: Size of the latent state. Default: 512 [S1, unofficial].
- $d_{hidden}$: Size of hidden layers. Default: 512 [S1, unofficial].
- $skip\_layers$: List of layer indices for skip connections. Default: $[1, 3]$ [S1, unofficial].
- $L$: Total number of linear layers in the network [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision and boundary handling are not specified in the sources [S1, unofficial].
- Degenerate input handling (e.g., zero or out-of-bounds voxel coordinates) is not specified in the sources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class ODENetwork(nn.Module):
    def __init__(self, latent_dim=512, hidden_dim=512, voxel_dim=512, skip_layers=(1, 3), num_layers=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.voxel_dim = voxel_dim
        self.skip_layers = set(skip_layers)
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i in self.skip_layers:
                in_features = latent_dim + voxel_dim + 1
            else:
                in_features = hidden_dim if i > 0 else latent_dim
            out_features = hidden_dim if i < num_layers - 1 else latent_dim
            self.layers.append(nn.Linear(in_features, out_features))

    def forward(self, z, voxel_embedding, t):
        h = z
        for i, layer in enumerate(self.layers):
            if i in self.skip_layers:
                t_expanded = t.unsqueeze(1)
                concat_input = torch.cat([z, voxel_embedding, t_expanded], dim=1)
                h = layer(concat_input)
            else:
                h = layer(h)
            if i < self.num_layers - 1:
                h = torch.relu(h)
            else:
                h = torch.tanh(h)
        return h
```

## Subtopics

### [Voxel-Conditioned Continuous Normalizing Flow (VC-CNF)](6313-voxel-conditioned-continuous-normalizing-flow-vc-cnf.md)
VC-CNF transforms a base Gaussian latent distribution into a shape-specific latent code conditioned on a voxel grid representation by integrating a time-dependent neural Ordinary Differential Equation (ODE) from $t=0$ to $t=1$. It builds on [ODENetwork (Conditioned Neural ODE)](5241-odenetwork-conditioned-neural-ode.md) by explicitly framing latent code generation as a continuous flow process.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]

## Background
ODENetwork was introduced in the context of generating 3D shapes using continuous normalizing flows conditioned on voxel grids [S1, unofficial]. It leverages the MLP with Input Skips architecture to incorporate spatial and temporal conditions into the latent state evolution [S1, unofficial].

## Sources
[S1] TurtleJayWang/VC-SDFGen, https://github.com/TurtleJayWang/VC-SDFGen, fetched 2026-10-28 (unofficial)
