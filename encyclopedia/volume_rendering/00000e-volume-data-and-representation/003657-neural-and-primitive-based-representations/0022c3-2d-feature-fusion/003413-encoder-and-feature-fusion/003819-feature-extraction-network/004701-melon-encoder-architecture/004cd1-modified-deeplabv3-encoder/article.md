# Modified DeepLabV3 Encoder

Also called: DeepLabV3 feature extractor, F_low encoder

## Overview
The Modified DeepLabV3 Encoder extracts low-resolution canonical features ($F_{low}$) from a single input image by modifying the standard DeepLabV3 architecture to accept explicit pixel coordinates and removing batch normalization [S1]. It uses a standard encoder-decoder structure with a ResNet34 backbone [S1].

## How it works
**Inputs and Outputs:**
- Input: A single RGB image $I$ of spatial dimensions $H \times W$ [S1].
- Output: A low-resolution feature map $F_{low}$ [S1].

**Data Structures:**
- Input Tensor: Shape $(5, H, W)$, where the first 3 channels are RGB and the last 2 channels are 2D pixel coordinates [S1].
- Architecture: Standard DeepLabV3 encoder-decoder with a ResNet34 backbone [S1].

**Steps:**
1. **Coordinate Generation:** Compute 2D pixel coordinates for each pixel in the input image [S1].
2. **Input Concatenation:** Concatenate the coordinate channels to the RGB channels, resulting in a 5-channel input tensor [S1].
3. **Architecture Modification:** Remove all instances of batch normalization from the DeepLabV3 architecture, which reintroduces bias terms in all convolutional layers [S1].
4. **Feature Extraction:** Pass the 5-channel tensor through the modified DeepLabV3 network [S1].
5. **Output Selection:** Extract the feature map from the decoder layer immediately before the bilinear upsampling and segmentation head to produce $F_{low}$ [S1].

**Formulas:**
Not given in the sources [S1].

**Parameters:**
Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class ModifiedDeepLabV3Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # First layer modified to accept 5 channels [S1]
        self.conv1 = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=True)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Standard ResNet34 stages [G]
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)
        
        # Standard DeepLabV3 decoder [G]
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=True),
        )
        self._remove_batch_norm_and_add_bias()

    def _make_layer(self, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
            )
        layers = [BasicBlock(inplanes, planes, stride, downsample)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes * BasicBlock.expansion, planes))
        return nn.Sequential(*layers)

    def _remove_batch_norm_and_add_bias(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight = None
                m.bias = None
                m.running_mean = None
                m.running_var = None
                m.num_batches_tracked = None
            elif isinstance(m, nn.Conv2d) and m.bias is None:
                m.bias = nn.Parameter(torch.zeros(m.out_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        # Generate 2D pixel coordinates normalized to [0, 1] [G]
        y_coords = torch.arange(H, device=x.device).float() / (H - 1)
        x_coords = torch.arange(W, device=x.device).float() / (W - 1)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        coords = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1).permute(0, 3, 1, 2)
        # Concatenate coordinates to RGB input [S1]
        input_tensor = torch.cat([x, coords], dim=1)
        # Pass through backbone [S1]
        x = self.conv1(input_tensor)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # Extract feature map from decoder before bilinear upsampling and segmentation head [S1]
        F_low = self.decoder(x)
        return F_low
```

**Edge Cases and Pitfalls:**
- **Batch Normalization:** Removing batch normalization is required to reintroduce bias terms in all convolutional layers, which are necessary for coordinate conditioning [S1].
- **Decoder Output:** The output $F_{low}$ must be extracted from the decoder layer immediately preceding the bilinear upsampling and segmentation head, as defined in the Pytorch Segmentation Models implementation [S1].

## Subtopics

### [Triplane Encoder for Single-Image Portrait View Synthesis](13338-triplane-encoder-for-single-image-portrait-view-synthesis.md)
The Triplane Encoder is a feed-forward pipeline that maps an unposed RGB image directly to a canonical triplane 3D representation, enabling real-time view synthesis without expensive GAN inversion or test-time optimization. It builds on [Modified DeepLabV3 Encoder](13321-modified-deeplabv3-encoder.md) by extracting low-resolution features and fusing them with high-resolution details via a Vision Transformer (ViT) and convolutional blocks to produce a triplane suitable for volumetric rendering. Unlike iterative inversion methods, this approach performs a single forward pass, distilling knowledge from a pre-trained generative model (EG3D) into a fast inference network.

### High-Resolution Encoder
The High-Resolution Encoder encodes the input image again to produce high-resolution features $F_{high}$ [S1]. Its input is the second layer output features of DeepLabV3, rather than the raw conditioning image, along with stacked pixel coordinates [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].

## Background
The Modified DeepLabV3 Encoder is part of the architecture for Real-Time Radiance Fields for Single-Image Portrait View Synthesis [S1]. It modifies the standard DeepLabV3 architecture [Chen et al. 2017] from the Pytorch Segmentation Models repository [Iakubovskii 2019] to accept pixel coordinates and remove batch normalization [S1].

## Sources
[S1] Real-Time Radiance Fields for Single-Image Portrait View Synthesis, https://doi.org/10.1145/3592460, fetched 2026-10-27
