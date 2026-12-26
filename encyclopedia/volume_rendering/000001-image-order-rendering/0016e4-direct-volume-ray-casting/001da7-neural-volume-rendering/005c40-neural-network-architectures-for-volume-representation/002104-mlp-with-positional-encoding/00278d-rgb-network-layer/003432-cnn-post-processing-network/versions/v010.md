# CNN Post-Processing Network
Also called: Lightweight CNN
## Overview
A post-processing convolutional neural network applied to MLP-decoded results to reduce boundary artifacts [S1]. It leverages neighboring regions to improve texture detail while avoiding multiview inconsistency [S2].
## How it works
**Inputs and Outputs:**
The input is the rendered image or feature map produced by the preceding MLP-based volume rendering step [S1, S2]. The output is the processed image with reduced boundary artifacts [S1] and improved texture detail [S2].

**Data Structures:**
The network is shallow; one implementation uses five convolution layers [S1], while another uses three [S2]. Each convolution layer uses 32 channels [S1]. No skip connections are added [S1]. Input padding uses a reflectance mode [S2]. Output trimming removes padding values to prevent checkerboard artifacts [S2].

**Steps:**
1. Input Padding: Apply reflectance padding to the input feature map to handle boundary conditions for convolution [S2].
2. Convolutional Processing: Pass the padded input through the convolutional layers. Each layer uses 3×3 kernels and ReLU activations [S2].
3. Output Trimming: Remove the padding values from the outputs of the convolutional layers to prevent checkerboard artifacts [S2].
4. Feature-to-RGB Conversion: Apply a feed-forward perceptron layer to convert the representation from feature space to RGB space [S2].
5. Training: Train the CNN using a loss function defined as the Mean Squared Error (MSE) between the MLP-decoded results and the ground-truth volume [S1].
6. Quantization: After training, quantize the network weights to 9 bits without subsequent fine-tuning [S1].

**Formulas:**
Loss Function (for training): Mean Squared Error (MSE) between the MLP-decoded results and the ground-truth (GT) volume [S1].
$$ L = \text{MSE}(I_{\text{MLP}}, I_{\text{GT}}) $$
Where $I_{\text{MLP}}$ is the image decoded by the MLP and $I_{\text{GT}}$ is the ground truth [S1].

**Parameters:**
CNN Architecture: 3 to 5 convolution layers depending on the implementation [S1, S2].
Channels: 32 per convolution layer [S1].
Kernel Size: 3×3 [S2].
Activation: ReLU [S2].
Quantization: 9 bits applied at the end of CNN training without fine-tuning [S1].

**Edge Cases and Pitfalls:**
Checkerboard artifacts are prevented by removing padding values in the outputs [S2]. Multiview inconsistency is avoided because the CNN is very shallow and performs no upsampling [S2]. The limited capacity does not guarantee removal of boundary artifacts when distortion is significant; remaining artifacts may still negatively impact rendering quality [S1]. Training overhead adds approximately 5 minutes to encoding time and 100 KB to model size [S1]. Decoding overhead adds approximately 50 seconds to decoding time due to sequential inference [S1].
## Subtopics

### Boundary Artifact Mitigation
A specific application targeting rendering artifacts caused by inconsistent outputs between adjacent disjoint volumetric blocks along their boundaries [S1]. It sets itself apart by addressing block-boundary issues in multiscale spatiotemporal representations [S1]. Choose this when using block-based neural representations like ECNR [S1]. It applies a lightweight CNN module to the output of the finest scale MLPs [S1]. The network consists of five convolution layers with 32 channels each and no skip connections [S1]. It is trained using an MSE loss between MLP-decoded results and ground-truth volume [S1]. After training, 9-bit quantization is applied without fine-tuning [S1].

### [Supplementary Feature Input for Super-Resolution](7251-supplementary-feature-input-for-super-resolution.md)
A technique where the super-resolution network accepts multiple feature maps alongside the low-resolution color image to improve reconstruction quality, specifically adapted for volumetric rendering. It sets itself apart from standard image super-resolution by incorporating volumetric-specific auxiliary data (depth, color-opacity vectors) to resolve ambiguities inherent in volume rendering, such as undefined depth in transparent regions.

### [2D Refinement Layers](12626-2d-refinement-layers.md)
2D Refinement Layers is an optional post-processing module applied to rendered images to enhance texture detail and prevent texture sticking artifacts under viewpoint changes. It builds on [CNN Post-Processing Network](7179-cnn-post-processing-network.md) by employing alias-free convolutional layers to maintain spatial consistency during camera movement.

## Operating characteristics
Decoding adds approximately 50 seconds due to sequential inference [S1]. Despite this, it remains significantly faster than neurcomp [S1]. The method adds approximately 100 KB to model size [S1]. It reduces boundary artifacts, improves texture detail, avoids multiview inconsistency, and prevents checkerboard artifacts [S1, S2]. Its limited capacity may not remove significant distortion artifacts, it adds sequential inference time, and it does not process each timestep independently in multiscale representations [S1]. Use it when block-based neural representations exhibit prominent boundary artifacts [S1], or when neighboring region processing is needed to improve texture detail without multiview inconsistency [S2]. Do not use it when extreme distortion exists that exceeds the CNN's capacity to correct [S1].
## Background
The method originated in the context of Efficient Compressive Neural Representation (ECNR) for time-varying volumetric datasets [S1]. It was introduced to address the issue of inconsistent outputs between adjacent blocks in multiscale spatiotemporal representations [S1]. The approach was also explored in AligNeRF for high-fidelity neural radiance fields [S2].
## Sources
[S1] ECNR: Efficient Compressive Neural Representation of Time-Varying Volumetric Datasets, https://doi.org/10.1109/pacificvis60374.2024.00017, fetched 2026-10-26
[S2] AligNeRF: High-Fidelity Neural Radiance Fields via Alignment-Aware Training, https://doi.org/10.1109/cvpr52729.2023.00013, fetched 2026-10-26
