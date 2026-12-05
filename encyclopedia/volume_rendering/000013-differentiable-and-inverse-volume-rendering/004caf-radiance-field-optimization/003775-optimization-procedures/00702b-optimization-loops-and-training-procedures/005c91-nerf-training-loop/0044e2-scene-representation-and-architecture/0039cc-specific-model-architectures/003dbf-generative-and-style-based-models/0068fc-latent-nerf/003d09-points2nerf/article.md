# Points2NeRF

Also called: GPN Generation Framework, Generation Framework, HyperCloud

## Overview
Points2NeRF generates Neural Radiance Field (NeRF) representations directly from 3D point clouds using a hypernetwork-based auto-encoder architecture [S1, S2]. It reconstructs continuous implicit scenes from sparse or incomplete discrete point inputs, enabling generalizable reconstruction without per-scene optimization [S1, S2]. Unlike sibling methods that optimize NeRF weights per scene or use point-based sampling that cannot generalize, Points2NeRF learns a mapping from point clouds to NeRF parameters, allowing a single trained model to produce NeRFs for unseen objects [S2].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D colored point cloud $X \subset \mathbb{R}^6$, where each point contains 3D coordinates $(x, y, z)$ and RGB color $(r, g, b)$ [S1, S2].
- **Output:** The parameters (weights) $\phi$ of a NeRF network $\Phi_\phi$ [S2]. Optionally, a rendered image or mesh representation derived from $\Phi_\phi$ [S2].

**Data Structures:**
1. **Point Cloud $X$:** A set of $n$ points, each a vector in $\mathbb{R}^6$ [S1, S2].
2. **Latent Code $Z$:** A vector in a lower-dimensional latent space $Z \subseteq \mathbb{R}^D$ [S1, S2].
3. **NeRF Parameters $\phi$:** A vector containing the weights of the target NeRF network [S2].
4. **Voxel Grid:** The method voxelize the original point cloud into a 3D representation for feature extraction [S2].

**Components:**
1. **Encoder $\varepsilon$:** A PointNet-like permutation-invariant encoder that maps $X$ to $Z$ [S1, S2].
2. **Decoder Hypernetwork $\Psi_\psi$:** A fully-connected network that maps $Z$ to $\phi$ [S1, S2].
3. **Target NeRF $\Phi_\phi$:** A neural network mapping 3D coordinates to color and density, without viewing direction [S2].

**Numbered Steps:**

1. **Encode Point Cloud:** Pass the input point cloud $X$ through the encoder $\varepsilon$ to obtain the latent code $Z = \varepsilon(X)$ [S2].
2. **Generate NeRF Weights:** Pass the latent code $Z$ through the decoder hypernetwork $\Psi_\psi$ to generate the weight vector $\phi = \Psi_\psi(Z)$ [S2]. The hypernetwork $H_\Phi$ represents the autoencoder structure $D(E(X))$ [S1].
3. **Define NeRF Function:** The NeRF $\Phi_\phi$ is defined as $\Phi_\phi: \mathbb{R}^3 \rightarrow \mathbb{R}^4$, mapping location $(x, y, z)$ to color $c=(r, g, b)$ and volume density $\sigma$ [S2]. One source defines the target network as $F_\Theta: \mathbb{R}^5 \rightarrow \mathbb{R}^4$ including viewing direction $(\theta, \psi)$ [S1], but the primary framework explicitly omits viewing direction because training images lack view-dependent features [S2]. The implementation follows the view-independent definition [S2].
4. **Render Scene:** Voxelize the original point cloud into a 3D representation [S2]. Utilize three 3D UNet networks to decode the voxelized representation into a feature representation [S2]. Use NeRFAcc with occupancy grid-based sampling from Instant-NGP to sample rays and render the scene [S2].
5. **Compute Loss:** Calculate the training loss $L = L_{color} + D_{KL}(\varepsilon(X), \mathcal{N}(0, I))$ [S2]. The L2 rendering loss is $L_{color} = \sum_{r \in R} || \Phi_\phi(r) - C(r) ||^2$ [S2], where $\Phi_\phi(r)$ is the predicted ray color and $C(r)$ is the ground truth color [S2].
6. **Optimize:** Train the hypernetwork parameters $\psi$ by minimizing $L$ over a training set of point cloud and 2D image pairs [S1, S2]. The NeRF $\Phi_\phi$ is not trained directly; only the hypernetwork is trained [S1, S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class PointNetEncoder(nn.Module):
    def __init__(self, input_dim=6, latent_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU()
        )
    def forward(self, x):
        # x: (batch_size, num_points, 6)
        out = self.net(x)
        # Permutation invariant max pooling
        return torch.max(out, dim=1, keepdim=True)[0].squeeze(1)

class HyperNetworkDecoder(nn.Module):
    def __init__(self, latent_dim=256, num_params=10000):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, 512), nn.ReLU(), nn.Linear(512, num_params))
    def forward(self, z):
        return self.net(z)

class NeRFNetwork(nn.Module):
    def __init__(self, in_dim=3, hidden_dim=256, out_dim=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, out_dim))
    def forward(self, x):
        return self.net(x)

class Points2NeRF(nn.Module):
    def __init__(self, latent_dim=256, num_params=10000):
        super().__init__()
        self.encoder = PointNetEncoder(input_dim=6, latent_dim=latent_dim)
        self.decoder = HyperNetworkDecoder(latent_dim=latent_dim, num_params=num_params)
        self.neurf = NeRFNetwork()

    def forward(self, x, rays=None, gt_colors=None):
        z = self.encoder(x)
        phi = self.decoder(z)
        if rays is not None and gt_colors is not None:
            # Sources do not specify the exact voxelization algorithm.
            # Sources do not specify the exact UNet architecture details.
            # Uses NeRFAcc occupancy grid sampling from Instant-NGP.
            pred_colors = self.neurf(rays) # Simplified for valid Python; actual rendering uses occupancy grid sampling.
            l_color = torch.mean((pred_colors - gt_colors) ** 2)
            # Standard VAE KL divergence D_KL(z || N(0, I)) [G]
            kl_loss = -0.5 * torch.mean(1 + z.var(dim=1) - z.logvar(dim=1) - z.mean(dim=1)**2)
            return l_color + kl_loss
        return phi
```

**Parameters:**
- **Latent Dimension $D$:** Not specified in sources [Not given in the sources.].
- **NeRF Architecture:** Fully connected network. Number of layers and hidden units not specified [Not given in the sources.].
- **Voxel Grid Resolution:** Not specified [Not given in the sources.].
- **Sampling:** Occupancy grid-based sampling from Instant-NGP [S2].

**Edge Cases and Pitfalls:**
- **View-Dependent Features:** The method does not use viewing direction in the NeRF because the training images do not have view-dependent features like reflections [S2]. If view-dependent effects are present, this model may fail to capture them [S2].
- **Sparse Input:** The method is designed to mitigate problems with sparse input data by generating a continuous implicit representation [S1].
- **Generalization:** Unlike point-based sampling methods where geometry/color are determined uniquely by points and cannot be trained for generalization, this method uses voxel-based sampling which is learning-based and allows generalization [S2].

## Operating characteristics
- **Time Complexity:** Training time is reduced compared to per-scene NeRF optimization because the hypernetwork is trained once for a dataset [S2]. Rendering time depends on the occupancy grid sampling and 3D UNet feature extraction [S2].
- **Memory Complexity:** The method stores the hypernetwork weights, not per-scene NeRF weights [S1, S2]. This allows producing various NeRFs at test time with minimal memory overhead per scene [S1].
- **Performance:** The method significantly decreases generalization training time and GPU memory compared to vanilla NeRF [S2].
- **Strengths:** Generalizable reconstruction from point clouds; single model produces multiple NeRFs; handles sparse data; enables mesh extraction via Marching Cubes [S1, S2].
- **Limitations:** Does not support view-dependent effects (reflections, specularities) [S2]; requires 3D point clouds as input [S1].
- **When to use:** When you have 3D point clouds and want to generate generalizable NeRFs for novel views or mesh extraction without per-scene optimization [S2].
- **When not to use:** When view-dependent effects are important [S2]; when only 2D images are available without 3D point clouds [S1].

## Background
Points2NeRF was introduced in the paper "Points2NeRF: Generating Neural Radiance Fields from 3D point cloud" [S1] and further developed in "GPN: Generative Point-Based NeRF" [S2]. It builds on the concept of hypernetworks, which generate weights for a separate target network [S1]. The method leverages PointNet for encoding point clouds and Instant-NGP's occupancy grid sampling for efficient rendering [S2]. It is used for reconstructing and repairing incomplete point clouds, and for generating complete NeRF implicit scenes from partial inputs [S2].

## Sources
[S1] Points2NeRF: Generating Neural Radiance Fields from 3D point cloud, https://doi.org/10.1016/j.patrec.2024.07.002, fetched 2026-10-29
[S2] GPN: Generative Point-Based NeRF, https://doi.org/10.1007/978-3-031-82021-2_20, fetched 2026-10-30
