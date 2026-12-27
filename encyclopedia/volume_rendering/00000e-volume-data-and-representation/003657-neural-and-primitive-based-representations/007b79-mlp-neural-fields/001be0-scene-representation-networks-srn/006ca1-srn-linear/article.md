# SRN+Linear

Also called: SRN-based models, Semantic SRN, Semi-Supervised SRN, Semi-Supervised Semantic SRN, Semi-Supervised Training for Semantic SRN

## Overview
SRN+Linear is a semi-supervised semantic segmentation method that leverages a pre-trained implicit neural scene representation (SRN) to perform per-point semantic segmentation while retaining its ability to represent appearance and geometry [S1]. It extracts pre-trained features from the neural scene representation and maps them to class probabilities using a simple linear transformation [S1]. Unlike 2D feature extractors which do not build a 3D-structure-aware representation, this method enables predictions about unseen perspectives and occluded parts [S1]. Unlike fully supervised training which requires massive labeled data, this method relies on a small subset of labeled masks after pre-training on unlabeled RGB data [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A large dataset of 2D posed RGB images (unlabeled) for pre-training; a small subset of human-annotated semantic segmentation masks (e.g., 30 masks) for fine-tuning; at test time, a single posed RGB image and/or label mask of an unseen instance [S1].
*   **Outputs:** Multi-view consistent novel RGB views and semantic segmentation views of the object instance [S1].

**Data Structures:**
*   **SRN (Hypernetwork):** 4-layer MLP with 256 units per layer, ReLU nonlinearities, and LayerNorm before each nonlinearity [S1].
*   **RGB Renderer:** 4-layer MLP with 256 units per layer, ReLU nonlinearities, and LayerNorm before each nonlinearity [S1].
*   **Raymarcher:** LSTM with 256 units [S1].
*   **Latent Code ($z_i$):** A code vector representing each object instance [S1].
*   **Feature Vector ($v$):** Output of the SRN, $v \in \mathbb{R}^{256}$ [S1].
*   **Linear Classifier (SEG):** Parameters are a weight matrix $W \in \mathbb{R}^{256 \times c}$ and a bias vector $b \in \mathbb{R}^c$, where $c$ is the number of semantic classes [S1].

**Numbered Steps:**

1.  **Pre-training (Unsupervised):** Pre-train the SRN weights, the latent embeddings $z_i$ for each object instance in the training set, and the RGB Renderer weights using only posed RGB images and their camera parameters [S1]. The goal is novel view synthesis [S1]. The SRN and RGB Renderer are initialized as 4-layer MLPs with 256 units, ReLU, and LayerNorm [S1]. The raymarcher is implemented as an LSTM with 256 units [S1]. Raymarching is performed for 10 steps [S1].
    *   *Training Schedule:* Train for 20,000 steps at 64×64 resolution with batch size 92, then train for an additional 85,000 steps at 128×128 resolution with batch size 16 [S1].
    *   *Optimizer:* ADAM with learning rate $4 \times 10^{-4}$ [S1].
    *   *Loss:* Image reconstruction loss [S1].

2.  **Freezing:** Freeze the latent code vectors $z_i$ and the weights of the SRN and the RGB Renderer [S1].

3.  **Linear Classifier Training (Semi-Supervised):** Train the linear segmentation classifier (SEG) on the pre-trained feature vectors $v$ [S1]. The features $v$ are extracted from the frozen SRN [S1]. The classifier is parameterized as a linear transformation to prevent overfitting given the limited labeled data [S1].
    *   *Data:* Human-annotated, posed semantic segmentation masks of a small subset of training images (e.g., 30 masks) [S1].
    *   *Parameters:* $W \in \mathbb{R}^{256 \times c}$ and $b \in \mathbb{R}^c$ [S1].
    *   *Loss:* Cross-entropy loss [S1].

4.  **Test Time Inference (Novel Instance):** Given a single posed RGB image and/or label mask of an unseen instance, infer the latent code $z_{new}$ of the novel object [S1]. This is done by freezing all network weights, initializing a new code vector $z$, and optimizing $z$ to minimize image reconstruction and/or cross-entropy losses [S1].
    *   *Loss Weighting:* Image reconstruction loss and cross-entropy loss are weighted 200:8 to equalize their magnitudes [S1].

5.  **Rendering:** Render multi-view consistent novel RGB and semantic segmentation views of the object instance using the inferred latent code $z_{new}$ and the frozen SRN/SEG [S1].

**Formulas:**
The class probabilities for a pixel are computed from the feature vector $v$ using the linear classifier:
$$ p = \text{softmax}(W v + b) $$
where $v \in \mathbb{R}^{256}$, $W \in \mathbb{R}^{256 \times c}$, $b \in \mathbb{R}^c$, and $c$ is the number of semantic classes [S1].

The total loss for the test-time latent code optimization is:
$$ L_{total} = 200 \cdot L_{recon} + 8 \cdot L_{CE} $$
where $L_{recon}$ is the image reconstruction loss and $L_{CE}$ is the cross-entropy loss [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class SRNLinear:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        # SRN: 4-layer MLP, 256 units, ReLU, LayerNorm [S1]
        self.srn = nn.Sequential(
            nn.Linear(3, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256)
        )
        # RGB Renderer: 4-layer MLP, 256 units, ReLU, LayerNorm [S1]
        self.renderer = nn.Sequential(
            nn.Linear(259, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 3)
        )
        # Raymarcher: LSTM with 256 units [S1]
        self.raymarcher = nn.LSTM(input_size=256, hidden_size=256, num_layers=1)
        # Linear Segmentation Classifier (SEG) [S1]
        self.seg_classifier = nn.Linear(256, num_classes)
        self.zs = None

    def pretrain_srn(self, rgb_images, camera_params):
        # Training schedule: 20k steps at 64x64 (bs=92), then 85k steps at 128x128 (bs=16) [S1]
        optimizer = optim.Adam(list(self.srn.parameters()) + list(self.renderer.parameters()) + list(self.raymarcher.parameters()), lr=4e-4)
        N = len(rgb_images)
        self.zs = torch.randn(N, 256)
        for step in range(105000):
            res = 64 if step < 20000 else 128
            bs = 92 if step < 20000 else 16
            batch_idx = torch.randint(0, N, (bs,))
            batch_z = self.zs[batch_idx]
            batch_images = rgb_images[batch_idx]
            rendered = self.render(batch_z, camera_params[batch_idx], res)
            loss = nn.functional.mse_loss(rendered, batch_images)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def freeze_srn(self):
        for param in self.srn.parameters(): param.requires_grad = False
        for param in self.renderer.parameters(): param.requires_grad = False
        for param in self.raymarcher.parameters(): param.requires_grad = False

    def train_linear_classifier(self, features, labels, num_epochs=100):
        optimizer = optim.Adam(self.seg_classifier.parameters(), lr=4e-4)
        for epoch in range(num_epochs):
            logits = self.seg_classifier(features)
            loss_ce = nn.functional.cross_entropy(logits, labels)
            loss = loss_ce
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def infer_latent_code(self, rgb_image, camera_params):
        z = torch.randn(1, 256, requires_grad=True)
        optimizer = optim.Adam([z], lr=4e-4)
        for _ in range(1000):
            rendered, _ = self.render(z, camera_params, resolution=128)
            loss_recon = nn.functional.mse_loss(rendered, rgb_image)
            # Loss weighting 200:8 applied during test-time optimization [S1]
            loss = 200 * loss_recon
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return z.detach()

    def render(self, z, camera_params, resolution):
        # Generate rays from camera parameters [G]
        origins = camera_params[:, :3]
        directions = camera_params[:, 3:]
        directions = directions / directions.norm(dim=1, keepdim=True)
        # Create pixel grid and sample points along rays [G]
        y, x = torch.meshgrid(torch.arange(resolution), torch.arange(resolution), indexing='ij')
        rays_o = origins.unsqueeze(1).unsqueeze(1).expand(-1, resolution, resolution, -1)
        rays_d = directions.unsqueeze(1).unsqueeze(1).expand(-1, resolution, resolution, -1)
        # Sample 10 steps along each ray [S1]
        t_vals = torch.linspace(0.0, 1.0, 10)
        points = rays_o + rays_d * t_vals.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        points = points.reshape(-1, 3)
        # Query SRN for features v [S1]
        features = self.srn(points)
        # Aggregate features along ray using LSTM raymarcher [S1]
        features = features.reshape(resolution, resolution, 10, 256)
        aggregated, _ = self.raymarcher(features)
        aggregated = aggregated[:, :, -1, :] # Take final hidden state
        # Render RGB [S1]
        rgb = self.renderer(torch.cat([aggregated, rays_d[:, :, 0, 0, :]], dim=-1))
        # Render Segmentation [S1]
        seg_logits = self.seg_classifier(aggregated)
        seg_probs = torch.softmax(seg_logits, dim=-1)
        return rgb, seg_probs

    def forward(self, z, camera_params, resolution):
        return self.render(z, camera_params, resolution)
```

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on the quality of the pre-trained features. If the SRN is not well-pretrained, the linear classifier may not perform well [S1].
*   **Degenerate Input:** If the input image is not posed correctly or lacks sufficient texture, the latent code inference may fail [S1].

## Subtopics

### SRN+U-Net Fully Supervised Reference
A fully supervised reference model that trains the SRN end-to-end with a U-Net segmentation classifier on the full training dataset [S1]. Unlike SRN+Linear, this model does not infer a compact, multi-modal 3D-aware representation [S1]. It performs semantic segmentation in image space and does not force the representation to encode all information necessary for 3D semantic reasoning [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Pre-training:** Two-phase schedule: 20,000 steps at 64×64 resolution (batch size 92), followed by 85,000 steps at 128×128 resolution (batch size 16) [S1].
*   **Linear Classifier Training:** Fast, as it only involves a linear transformation and a small dataset (30 masks) [S1].
*   **Inference:** Requires optimizing the latent code $z$ for each novel instance, which can be time-consuming [S1].

**Measured Performance:**
*   **Hardware:** SRN-based models use Nvidia RTX8000 GPUs [S1].
*   **Resolution:** 64×64 and 128×128 [S1].
*   **Batch Size:** 92 (64×64), 16 (128×128) [S1].

**Scaling:**
*   The method scales with the number of semantic classes $c$ [S1].
*   The method scales with the complexity of the SRN (number of layers and units) [S1].

**Strengths and Limitations:**
*   **Strengths:** Requires only a small amount of labeled data (30 masks) [S1]. Enables multi-view consistent semantic segmentation [S1]. Leverages 3D-structure-aware representation [S1].
*   **Limitations:** Requires pre-training on a large dataset of RGB images [S1]. Inference for novel instances requires optimization [S1].

**When to Use:**
*   When labeled data is scarce but unlabeled RGB data is abundant [S1].
*   When multi-view consistent semantic segmentation is required [S1].

**When Not to Use:**
*   When a fully supervised approach is preferred and massive labeled datasets are available [S1].

## Background
**Origin:**
SRN+Linear was introduced in the paper "Semantic Implicit Neural Scene Representations With Semi-Supervised Training" [S1]. It builds on the Scene Representation Networks (SRN) proposed by Sitzmann et al. [S1].

**History and Development:**
The method was developed to address the limitation of existing implicit representations that primarily estimate appearance and/or 3D geometry [S1]. It demonstrates that an existing implicit representation (SRN) can be multi-modal, performing per-point semantic segmentation while retaining its ability to represent appearance and geometry [S1].

**Usage:**
The method is used for 3D novel view and semantic label synthesis given only 2D images and their camera parameters [S1]. It is applicable to tasks in inverse graphics and 3D computer vision [S1].

## Sources
[S1] Semantic Implicit Neural Scene Representations With Semi-Supervised Training, https://doi.org/10.1109/3dv50981.2020.00052, fetched 2026-10-26
