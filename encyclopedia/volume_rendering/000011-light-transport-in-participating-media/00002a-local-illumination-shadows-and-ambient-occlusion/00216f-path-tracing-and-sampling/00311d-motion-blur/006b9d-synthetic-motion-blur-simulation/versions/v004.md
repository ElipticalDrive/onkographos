# Synthetic Motion Blur Simulation

Also called: Stochastic Motion Blur for Training

## Overview
Synthetic Motion Blur Simulation generates blurry training images from sharp RGB-D sequences by stochastically applying a motion blur simulator with controlled size and intensity parameters [S1]. It serves as a data augmentation strategy to prevent hybrid neural rendering models from overfitting to sharp rendered images when trained against blurry real-world reference images [S1]. Unlike [Motion Blur via Sub-frame Optimization](11034-motion-blur-via-sub-frame-optimization.md), which optimizes sub-frame representations, this method applies explicit convolutional blur kernels to rendered patches during the training phase only [S1].

## How it works
### Inputs and Outputs
* **Inputs:** Sharp RGB image or rendered image patch $C$, reference image patch $C_{gt}$ [S1].
* **Outputs:** Blurry training image or optimized rendered patch [S1].

### Data Structures
* **Blur Kernel $B_i$:** A 2D convolution kernel representing motion in a specific direction and distance [S1].
* **Parameters:** Size parameter $k$ (moving distance), intensity parameter $\phi$ (shake level), number of directions $N_v$, and number of distances $N_d$ [S1].

### Numbered Steps
1. For stochastic augmentation on training data, sample a random value for each sharp RGB image; if it is less than 0.75, apply the motion blur simulator; otherwise, retain the sharp image [S1].
2. Sample the size parameter $k$ uniformly from $(3, 16)$ and the intensity parameter $\phi$ uniformly from $(0, 0.1)$ [S1].
3. Apply the motion blur simulator to the sharp image using $k$ and $\phi$ to produce a blurry training image [S1].
4. For kernel-based patch optimization, create a set of blur kernels $B_i$ for $i = 0$ to $N_v \times N_d$, covering $N_v$ directions and $N_d$ distances [S1].
5. Assign $i=0$ to represent no blur simulation [S1].
6. Sample $8 \times 8$ patches with dilations from the rendered result $C$ [S1].
7. Apply all blur kernels to the rendered result to obtain blurred image patches $\hat{C}_i = \text{Conv}(C, B_i)$ [S1].
8. Calculate the photo-metric loss $L_i$ for each kernel: $L_i = \|\hat{C}_i - C_{gt}\|_2$ [S1].
9. Select the kernel $i$ that yields the minimum loss: $L_{\text{color}} = \min \{ L_i \mid i = 0, \dots, N_v \times N_d \}$ [S1].

### Formulas
* $\hat{C}_i = \text{Conv}(C, B_i)$: Convolution of the rendered patch $C$ with blur kernel $B_i$ to produce the blurred patch $\hat{C}_i$ [S1].
* $L_i = \|\hat{C}_i - C_{gt}\|_2$: L2 photo-metric loss between the blurred patch $\hat{C}_i$ and the reference patch $C_{gt}$ [S1].
* $L_{\text{color}} = \min \{ L_i \mid i = 0, \dots, N_v \times N_d \}$: Minimum loss across all kernels, used to select the best-fitting blur kernel [S1].

### Parameters
* **Blur Probability:** 0.75 per image [S1].
* **Size Parameter $k$:** Controls moving distance, uniformly sampled from $k \in (3, 16)$ [S1].
* **Intensity Parameter $\phi$:** Determines shake level in the moving direction, uniformly sampled from $\phi \in (0, 0.1)$ [S1].
* **Number of Directions $N_v$:** Typical value is 12 (4 symmetrical directions: 'left-right', 'up-down', 'top left-bottom down', 'bottom left-top right'; and 8 asymmetrical directions) [S1].
* **Number of Distances $N_d$:** Typical value is 3 (distances 1, 2, 4) [S1].
* **Patch Size:** $8 \times 8$ patches with dilations [S1].

### Edge Cases and Pitfalls
* **Inference:** The blur simulation process is removed during inference to produce sharp images $C$ [S1].
* **Motion Assumption:** The method assumes that the camera moves in one direction at a given moment while capturing high frame rate videos [S1].
* **Performance:** This method runs faster and is more memory efficient than methods requiring extra ray rendering or exhaustive per-view embedding optimization, such as Deblur-NeRF [S1].

## Subtopics

### Synthetic Motion Blur Simulation for Training
This variant explicitly constructs a discrete set of blur kernels and applies them to rendered image patches to preserve sharpness during training by comparing blurred rendered patches with reference patches [S1]. It differs from the stochastic augmentation mode by using a predefined kernel grid ($N_v \times N_d$) and selecting the best fit via minimum photo-metric loss [S1]. It is applied during training to mitigate the negative influence of blurry reference images on model optimization, while the simulation process is explicitly removed during inference to produce sharp images [S1]. Typical parameters are $N_v=12$ and $N_d=3$ [S1].

## Operating characteristics
The method runs faster and is more memory efficient than approaches requiring extra ray rendering or exhaustive per-view embedding optimization [S1]. It scales well to large-scale scenes with dense views [S1]. It effectively addresses the negative influence of blurry reference images on model optimization [S1]. It is suitable for training neural rendering models on datasets containing blurry real-world references alongside sharp synthetic data [S1]. It must not be used during inference, as the blur simulation is explicitly removed to produce sharp images [S1].

## Background
The method was proposed in "Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur" [S1]. It addresses the negative influence of blurry reference images on optimizing hybrid neural rendering models [S1]. The approach is complementary to content-aware blur detection, which down-weights blurry images based on blurriness scores [S1]. The method was tested on ScanNet and synthetic data generated from Habitat-sim [S1].

## Sources
[S1] Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur, http://arxiv.org/abs/2304.12652v1, fetched 2026-10-27
