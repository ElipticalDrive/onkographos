# Neural Density-Distance Fields

Also called: NeDDF (Neural Density-Distance Fields), Neural Density-Distance Fields (NeDDF) Architecture

## Overview
Neural Density-Distance Fields (NeDDF) is a method that reciprocally constrains distance and density fields, extending the distance field formulation to adapt to any density field [S1, unofficial]. It allows for boundaryless scenes and complex shapes by deriving density from the first derivative of an output distance field $D$ [S1, unofficial]. Unlike standard NeRF which optimizes density $\sigma$ directly, NeDDF optimizes a distance field $D$ and computes $\sigma$ via $\nabla D$, requiring careful setup of Positional Encoding (PE) and activation functions to handle second derivatives [S1, unofficial]. It provides competitive novel view synthesis quality, more stable meshes, and a broader range of valid camera poses than NeRF, while handling transparency and thin surfaces better than NeuS by interpreting occupancy as lower density [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D spatial position $\mathbf{p} \in \mathbb{R}^3$ and scalar depth $d$ [S1, unofficial].
*   **Outputs:**
    *   Distance field value $D(\mathbf{p}) \in \mathbb{R}$ [S1, unofficial].
    *   Color $\mathbf{c}(\mathbf{p}) \in \mathbb{R}^3$ [S1, unofficial].
    *   Auxiliary gradient component $\frac{\partial D}{\partial w}$ (internal to the network for cusp handling) [S1, unofficial].

**Data Structures and Layout:**
The network consists of two parallel branches sharing the same input processing [S1, unofficial]:
1.  **Distance Branch:**
    *   Input: Concatenated PE vectors [S1, unofficial].
    *   Layers: Dense(256) $\rightarrow$ Activation $\rightarrow$ Dense(256) $\rightarrow$ Activation $\rightarrow$ Dense(256) $\rightarrow$ Activation [S1, unofficial].
    *   Output: $D(\mathbf{p})$ [S1, unofficial].
2.  **Color Branch:**
    *   Input: Concatenated PE vectors [S1, unofficial].
    *   Layers: Dense(256) $\rightarrow$ Activation $\rightarrow$ Dense(256) $\rightarrow$ Activation $\rightarrow$ Dense(256) $\rightarrow$ Activation $\rightarrow$ Dense(128) $\rightarrow$ Activation [S1, unofficial].
    *   Output: $\mathbf{c}(\mathbf{p})$ (size 3) [S1, unofficial].

**Input Processing:**
The input to the MLPs is a concatenation of three Positional Encoding (PE) vectors: standard PE $\gamma(\mathbf{p})$ (size 60), distance PE $\gamma(d)$ (size 24), and damped PE $\gamma'(\mathbf{p})$ (size 60) [S1, unofficial].

Standard PE $\gamma(\mathbf{p})$ for position $\mathbf{p}$ with frequency bands $L$:
$$ \gamma(\mathbf{p}) = [\sin(\mathbf{p}), \cos(\mathbf{p}), \dots, \sin(2^{L-1}\mathbf{p}), \cos(2^{L-1}\mathbf{p})]^T $$
Damped PE $\gamma'(\mathbf{p})$ dampens high-frequency terms by $1/2^{L-1}$ to keep the scale in the single-differentiation hierarchy same as original PE:
$$ \gamma'(\mathbf{p}) = [\sin(\mathbf{p}), \cos(\mathbf{p}), \dots, \frac{1}{2^{L-1}}\sin(2^{L-1}\mathbf{p}), \frac{1}{2^{L-1}}\cos(2^{L-1}\mathbf{p})]^T $$

**Density Calculation:**
Density $\sigma(\mathbf{p})$ is derived from the distance field $D(\mathbf{p})$ and its gradient $\nabla D(\mathbf{p})$ [S1, unofficial]. The view-independent distance field is defined as the minimum volumetric depth over all viewing directions $\mathbf{v} \in S^2$:
$$ D(\mathbf{p}) := \min_{\mathbf{v} \in S^2} [d(\mathbf{p}, \mathbf{v})] $$
where volumetric depth is:
$$ d(\mathbf{p},\mathbf{v}) := t_n + \int_{t_n}^{t_f} t T(t) \sigma(\mathbf{r}(t)) dt $$
and transmission $T(t) = \exp \left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s))ds \right)$ [S1, unofficial].

The optimal view direction $\mathbf{v}_n$ is recovered from the gradient:
$$ \mathbf{v}_n = -\frac{\nabla D(\mathbf{p})}{\|\nabla D(\mathbf{p})\|_2} $$
The density is obtained from the directional derivative of the distance field along the gradient direction [S1, unofficial]. The derivative is expressed as:
$$ \frac{\partial D(\mathbf{r}(t))}{\partial t} = \nabla D(\mathbf{p}) \cdot \mathbf{v} = -\|\nabla D(\mathbf{p})\|_2 $$
Combining this with the definition of the derivative via depth limits yields the exact density formula:
$$ \sigma(\mathbf{p}) = \frac{1 - \|\nabla D(\mathbf{p} - t_n \mathbf{v})\|_2}{D(\mathbf{p} - t_n \mathbf{v}) - t_n} $$
Assuming $t_n$ is small and $D(\mathbf{p} - t_n \mathbf{v}) \simeq D(\mathbf{p}) + t_n$, the approximated density calculation is:
$$ \sigma(\mathbf{p}) \simeq \frac{1 - \|\nabla D(\mathbf{p})\|_2}{D(\mathbf{p})} $$

**Cusp Handling (Auxiliary Gradient):**
Distance fields are not differentiable at cusps where the minimum distance direction switches, causing small gradient values to convert to false densities [S1, unofficial]. To handle this, the distance field domain is extended from 3D $[x,y,z]$ to 4D hyperspace $[x,y,z,w]$ with an auxiliary gradient axis $w$ [S1, unofficial]. The slice at $w=0$ is the distance field [S1, unofficial]. Gradient components $\frac{\partial D}{\partial w}$ are distributed to suppress spurious densities near cusps [S1, unofficial].

A heuristic constraint is applied when $\frac{\partial D}{\partial t} > 0$:
$$ \frac{\partial^2 D}{\partial t \partial w} = \alpha \frac{1}{D} \frac{\partial D}{\partial w} $$
where $\alpha$ is a hyperparameter determining the scale of the auxiliary gradient [S1, unofficial]. To handle instability around $D=0$ and $\frac{\partial D}{\partial w}=0$, a weight coefficient $\beta$ is introduced:
$$ \beta = D \left(\frac{\partial D}{\partial t}\right)^2 \frac{\partial D}{\partial w} $$
Note: $\beta$ is separated from the calculation graph during training (stop-gradient) [S1, unofficial].

The shape constraint objective function $L_{const}$ over $M$ sampling points $\mathcal{P}$ is:
$$ L_{const} = \frac{\lambda_{const}}{M} \sum_{\mathbf{p} \in \mathcal{P}} \beta \left[\frac{\partial^2 D}{\partial t \partial w} - \frac{\alpha}{D(\mathbf{p})} \frac{\partial D}{\partial w}\right]^2 $$

**Reprojection Error and Localization:**
In estimating camera poses, finding the pseudo-correspondence points for each ray provides the calculation of the reprojection error [S1, unofficial]. For each ray, points closer to observed color $C(\mathbf{q})$ than estimated $\hat{C}(\mathbf{q})$ are selected [S1, unofficial]. The near-surface point is $\mathbf{p}_i - D_i(\nabla D_i)$ [S1, unofficial]. The weight $g_i$ for sampling point $\mathbf{p}_i$ is:
$$ g_i = \mathrm{softmax}\left(-\lambda_D \frac{D_i \|\nabla D_i \times \mathbf{v}\|_2}{t_i} - \lambda_c \|\mathbf{C}(\mathbf{q}) - \mathbf{c}_i\|_2\right) $$
where $\lambda_D$ and $\lambda_c$ are hyperparameters [S1, unofficial]. The reprojection error measures the distance $\|\mathbf{q} - \hat{\mathbf{q}}\|_2$ between pixel coordinates of ray $\mathbf{q}$ and projected pseudo-correspondence point $\hat{\mathbf{q}}$ [S1, unofficial].

**Blank Region Penalty:**
To constrain the color field in regions outside the object (where $\|\nabla D_i\|_2$ is small):
$$ L_{blank} = \sum_i \|\nabla c_i (\nabla D_i)^T \|_2^2 $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class TanhExp(nn.Module):
    """Activation function with continuous second derivative [S1, unofficial]."""
    def forward(self, x):
        return torch.tanh(x) * torch.exp(x)

class NeDDF(nn.Module):
    def __init__(self, L_pos=10, L_depth=12):
        super().__init__()
        self.L_pos = L_pos
        self.L_depth = L_depth
        # Distance branch: Dense(256) -> activate -> Dense(256) -> activate -> Dense(256) -> activate -> Output D [S1, unofficial]
        self.dist_mlp = nn.Sequential(
            nn.Linear(144, 256), TanhExp(),
            nn.Linear(256, 256), TanhExp(),
            nn.Linear(256, 256), TanhExp(),
            nn.Linear(256, 1)
        )
        # Color branch: Dense(256) -> activate -> Dense(256) -> activate -> Dense(256) -> activate -> Dense(128) -> activate -> Output Cf [S1, unofficial]
        self.color_mlp = nn.Sequential(
            nn.Linear(144, 256), TanhExp(),
            nn.Linear(256, 256), TanhExp(),
            nn.Linear(256, 256), TanhExp(),
            nn.Linear(256, 128), TanhExp(),
            nn.Linear(128, 3)
        )

    def positional_encoding(self, x, L):
        """Standard PE: sin/cos of p scaled by powers of 2 from 1 to 2^(L-1) [S1, unofficial]."""
        freq_bands = 2.0 ** torch.linspace(0, L-1, L).to(x.device)
        pe = []
        for freq in freq_bands:
            pe.append(torch.sin(x * freq))
            pe.append(torch.cos(x * freq))
        return torch.cat(pe, dim=-1)

    def damped_positional_encoding(self, x, L):
        """Damped PE: highest frequency terms scaled by 1/2^(L-1) [S1, unofficial]."""
        freq_bands = 2.0 ** torch.linspace(0, L-1, L).to(x.device)
        pe = []
        for freq in freq_bands:
            pe.append(torch.sin(x * freq))
            pe.append(torch.cos(x * freq))
        damping = 1.0 / (2.0 ** (L-1))
        pe[-2] *= damping
        pe[-1] *= damping
        return torch.cat(pe, dim=-1)

    def forward(self, p, d):
        """p: (N, 3), d: (N, 1) scalar depth [S1, unofficial]."""
        pe_std = self.positional_encoding(p, self.L_pos)
        pe_damp = self.damped_positional_encoding(p, self.L_pos)
        pe_d = self.positional_encoding(d, self.L_depth) # Distance PE gamma(d) size 24 [S1, unofficial]
        input_concat = torch.cat([pe_std, pe_d, pe_damp], dim=-1)
        D = self.dist_mlp(input_concat)
        c = self.color_mlp(input_concat)
        return D, c

    def compute_density(self, D, grad_D, t_n=0.0):
        """Approximated density: sigma = (1 - ||grad_D||) / D [S1, unofficial]."""
        norm_grad = torch.norm(grad_D, dim=-1, keepdim=True)
        return (1.0 - norm_grad) / (D + 1e-6)

    def compute_auxiliary_gradient_penalty(self, D, grad_Dw, grad_Dt, grad_Dt_w, alpha, lambda_const, M):
        """Shape constraint penalty L_const [S1, unofficial]."""
        beta = D * (grad_Dt ** 2) * grad_Dw
        beta = beta.detach() # Stop-gradient [S1, unofficial]
        term = grad_Dt_w - (alpha / (D + 1e-6)) * grad_Dw
        return (lambda_const / M) * torch.sum(beta * term**2)
```

**Parameters:**
*   $\alpha$: Hyperparameter for auxiliary gradient shape. Values $\le 1$ make gradient active in narrower range; larger values concentrate gradient near cusps [S1, unofficial].
*   $\lambda_{const}$: Hyperparameter for shape constraint objective [S1, unofficial].
*   $\lambda_D$: Hyperparameter for distance component in reprojection weight [S1, unofficial].
*   $\lambda_c$: Hyperparameter for color component in reprojection weight [S1, unofficial].
*   MLP Width: 256 neurons per hidden layer [S1, unofficial].
*   Activation: `tanhExp` (second derivative is continuous) [S1, unofficial].
*   Optimizer: Adam with exponential decay for camera pose (6D SE(3) parameter) [S1, unofficial].
*   Sampling: 256 rays per iteration for interest region sampling [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Cusps:** Distance fields are not differentiable at cusps, causing false densities. Mitigated by auxiliary gradient in 4D hyperspace [S1, unofficial].
*   **Interior Objects:** Lack of distance field information inside objects. NeDDF is based on UDF, so it cannot provide helpful gradient directions in the interior object region [S1, unofficial].
*   **Discontinuities:** View direction $\mathbf{v}_n$ has discontinuities, making gradient-based calculation difficult [S1, unofficial].
*   **Numerical Stability:** Density is undefined for $D \sim 0$. Also, from $t_n > 0$, density is limited to $\sigma(\mathbf{p}) < 1/t_n$ [S1, unofficial].
*   **PE Instability:** Standard PE amplifies high-frequency elements in the density derivative hierarchy by a scale difference of $2^{L-1}$, making learning unstable. Damped PE is used to mitigate this [S1, unofficial].
*   **Color Quality:** Color field reconstruction performance is worse than NeRF for the same network size because damped PE neglects high-frequency components in the non-derivative hierarchy [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. However, it retains the same formulation as NeRF, implying similar complexity to standard NeRF, which is time-consuming for optimization and rendering [S1, unofficial].
*   **Measured Performance:** Evaluated on the NeRF synthetic dataset (Lego, Drums, Ficus, Hotdog, Chair, Materials, Mic, Ship) [S1, unofficial]. PSNR results are competitive with NeRF and NeuS but slightly inferior to state-of-the-art methods [S1, unofficial].
    *   Lego: 32.91 (NeDDF) vs 32.54 (NeRF) vs 27.18 (NeuS).
    *   Chair: 29.11 (NeDDF) vs 33.00 (NeRF) vs 27.69 (NeuS).
    *   Hotdog: 30.85 (NeDDF) vs 36.18 (NeRF) vs 32.14 (NeuS).
*   **Strengths:** More stable meshes, broader range of valid camera poses for localization, handles transparency and thin surfaces better than NeuS [S1, unofficial].
*   **Limitations:** Slightly inferior PSNR to SOTA, worse color reconstruction than NeRF for same size, lack of interior distance info, time-consuming optimization [S1, unofficial].
*   **Evaluation Context:** Tested for novel view synthesis and camera pose localization (reprojection error) on the NeRF synthetic dataset (Lego scene) [S1, unofficial].

## Background
Neural Density-Distance Fields (NeDDF) was proposed to represent reciprocally constrained distance and density fields [S1, unofficial]. It extends the distance field formulation to adapt to any density field, allowing for boundaryless scenes and complex shapes [S1, unofficial]. The method was evaluated on the NeRF synthetic dataset for novel view synthesis and camera pose localization [S1, unofficial]. It builds on the principles of NeRF [14] and NeuS [24], addressing limitations of boundary-based distance fields like NeuS [S1, unofficial].

## Sources
[S1] Neural Density-Distance Fields, https://doi.org/10.48550/arXiv.2207.14455, fetched 2026-10-27 (unofficial)
