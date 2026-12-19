# Reference Image Guided Colorization
## Overview
Reference Image Guided Colorization automates the assignment of color to monochromatic volume data by transferring visual attributes from a database of semantically similar, colored reference images [S1, unofficial]. It solves the problem of tedious manual transfer function design by deriving color from deep semantic correspondence and opacity directly from voxel luminance [S1, unofficial]. It sets itself apart from post-processing color transfer methods (like [Color Transfer](13520-color-transfer.md)) by operating on the raw volume data structure during the rendering pipeline preparation, rather than adjusting the final rendered pixel colors [G].

## Shared principles
The family shares the core mechanism of using an external reference image or set of images to define the color palette and texture for a target monochromatic volume [G]. The general workflow involves:
1. **Reference Selection**: Identifying the most appropriate reference image(s) based on semantic similarity to the target volume or specific slices [G].
2. **Attribute Transfer**: Mapping the visual attributes (color, texture, style) from the reference to the target structure, often achieved through deep feature matching or statistical alignment [G].
3. **Filtering/Refinement**: Isolating the desired color information from the transferred attributes, often removing high-frequency texture or style details that do not belong to the anatomical structure, using filters like the Guided Image Filter [G].
4. **Opacity/Alpha Derivation**: Computing the alpha channel for volume rendering, typically derived from the original target volume's intensity or luminance, as the reference image's opacity is not directly applicable to the volumetric density [G].
5. **Rendering**: Combining the colorized RGB data with the derived alpha channel for direct volume rendering [G].

## Subtopics

### [Reference Based Color Transfer for Medical Volume Rendering](11552-reference-based-color-transfer-for-medical-volume-rendering.md)
This method automates the colorization of monochromatic medical volume data (CT/MRI) by transferring visual attributes from a database of semantically similar colored reference images (e.g., cryosections). It eliminates the need for manual 1D or multidimensional transfer function interaction by deriving color from deep semantic correspondence and opacity directly from voxel luminance. Unlike traditional volume rendering which requires tedious user trial-and-error, this approach maps intensity to color automatically, requiring only a comparatively small set of reference images rather than large-scale training data.

### [Color Transfer](13520-color-transfer.md)
Color Transfer is a technique applied to improve the color match between final volume renderings and an input style image. It builds on [Reference Image Guided Colorization](13231-reference-image-guided-colorization.md) and serves as a post-processing step to align the chromatic appearance of a rendered scene with a reference aesthetic [G]. It operates on the final rendered pixel colors rather than intermediate neural features or raw volume data [G].

### [Trained Exposure Application](13959-trained-exposure-application.md)
Trained Exposure Application applies a learned per-image 3x3 color transform and 3D bias vector to rendered RGB images to match training-time exposure conditions.

### [Histogram Matching](17494-histogram-matching.md)
Histogram Matching (also known as Color Alignment) is a statistical color transfer technique that maps the color distribution of a source image to that of a target reference image by aligning their cumulative distribution functions (CDFs). It solves the problem of color discrepancies arising from different sensors, ensuring visual consistency across multi-view or multi-sensor data.

### [Membrane-Based Correction](20057-membrane-based-correction.md)
Membrane-Based Correction is a post-processing method designed to fix visual artifacts, such as broken color transitions and disocclusions, that arise after volumetric editing. It specifically addresses the issue of "leftover matter" (superfluous density) captured at the boundary of an undeformed cage during deformation. Unlike standard Poisson editing which is computationally expensive in 3D, this method approximates the solution using a color correction membrane based on Mean Value Coordinates (MVC), allowing for efficient integration with tetrahedral interpolation schemes.

### Guided Image Filter Colorization
- **Definition**: A colorization technique applied after gamma encoding to transfer color from a reference image to a target image [S1, unofficial].
- **Parameters**: Radius $r = 16$; Regularization term $\epsilon = 2$ [S1, unofficial].

### Fast Global Smoother Filter Colorization
- **Definition**: A colorization technique applied after gamma encoding to transfer color from a reference image to a target image [S1, unofficial].
- **Parameters**: Lambda $\lambda = 0.2$; Alpha $\alpha = 1.8$; Lambda $\lambda = 32$ [S1, unofficial].

### Color Editing Loss
- **Definition**: Loss function for color editing, combining reconstruction loss against user-specified foreground/background colors and regularization loss to prevent large weight deviations [S2].
- **Steps**: Optimize $L_{color}$ over latent color vector $z(c)$ and $F_{rad}$ using Adam optimizer with learning rate $10^{-2}$ [S2].
- **Formula**: $L_{color} = L_{rec} + \lambda_{reg} \cdot L_{reg}$, where $L_{reg}$ penalizes squared difference between original and updated model weights [S2].
- **Parameters**: Regularization weight $\lambda_{reg}: 10$ [S2].

### Image-based Coloring
- **Definition**: A practical alternative to manual painting where voxel colors are derived from an appearance source image aligned with the 3D object [S3].
- **Steps**: Un-project the color of the pixels from the appearance source image directly onto the voxels; Project the centers of the voxels to the image using the camera parameters; Take the color for every voxel from the pixel it falls into [S3].
- **Parameters**: Input: An appearance source image $A$ aligned with the 3D object [S3].
- **Pitfalls**: Requires aligned images with the 3D objects, though recent 2D-to-3D alignment advances can provide this automatically [S3].

### Image Translation
- **Definition**: Input consists of the rerendered image $S$ (generated by splatting voxels onto the image plane) plus the light position as an additional channel [S3].
- **Comparison**: Produces typical GAN artifacts and cannot estimate shadows properly [S3].

### Grayscale Conversion
- **Steps**: Instantiate `vtkImageLuminance` filter; Connect the source image output to the filter's input; Execute the filter pipeline to compute and output the grayscale image [S4, unofficial].

### SparseNeuS Pixel-based Color Blending
- **Steps**: Project query location $q$ onto input image feature maps $\{F_i\}$ to extract features $\{F_i(q)\}$ using bilinear interpolation; Calculate the mean and variance of the features $\{F_i(q)\}$ from different views to capture global photographic consistency; Concatenate each feature $F_i(q)$ with the mean and variance, then feed into a tiny MLP to generate new feature $F'_i(q)$; Normalize the blending weights $\{w^q_i\}$ using a Softmax operator; Project query location $q$ to input images to obtain projected colors $\{I_i(q)\}$ [S5].
- **Formulas**:
  - $w^q_i = f_c(F'_i(q), M(q), \Delta d_i)$, where $w^q_i$ is the blending weight for image $i$, $f_c$ is an MLP network, $F'_i(q)$ is the processed feature, $M(q)$ is the geometry encoding feature, and $\Delta d_i = d - d_i$ is the viewing direction difference between query ray direction $d$ and input image viewing direction $d_i$ [S5].
  - $c_q = \sum_{i=0}^{N-1} w^q_i \cdot I_i(q)$, where $c_q$ is the predicted color of $q$, $w^q_i$ are the blending weights, and $I_i(q)$ are the projected colors [S5].

## Background
The concept of transferring color from reference images to volume data has evolved from manual painting tools to automated deep learning approaches [G]. Early methods relied on user interaction or simple statistical matching [G]. The introduction of Deep Image Analogy allowed for semantic correspondence-based color transfer, where deep features from a pre-trained network are used to establish dense correspondences between target and reference images via PatchMatch algorithms [S1, unofficial]. This approach was specifically adapted for medical volume rendering to automate the colorization of CT/MRI data using histological reference images [S1, unofficial]. Other variants include histogram matching for sensor consistency [17494-histogram-matching.md], image-based coloring for voxel painting [S3], and neural rendering approaches like SparseNeuS that blend colors from multiple sparse views [S5]. The field also includes post-processing techniques like [Color Transfer](13520-color-transfer.md) and [Trained Exposure Application](13959-trained-exposure-application.md) to refine the final rendered appearance [G].

## Sources
[S1] Reference Based Color Transfer for Medical Volume Rendering, https://doi.org/10.48550/arxiv.2210.08083, fetched 2026-10-26 (unofficial)
[S2] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S3] Neural Voxel Renderer: Learning an Accurate and Controllable Rendering Tool, https://doi.org/10.1109/cvpr42600.2020.00546, fetched 2026-10-26
[S4] researchxr/3DMR, https://github.com/researchxr/3DMR, fetched 2026-10-27 (unofficial)
[S5] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26
