# CNN-based Image Retrieval

Also called: AlexNet retrieval, CNN-Based Image Matching, Image retrieval compartment

## Overview
A method to measure image similarity distances between a user's Target Image Query (TIQ) and database images using high-level features extracted by a Convolutional Neural Network (CNN) [S1]. It extracts regional spatial semantics (shapes, textures, and spatial relationships) from co-planar images along a ray to differentiate Segments of Interest (SOIs) that have similar intensity values but distinct visual structures [S1]. It sets itself apart from intensity-profile-based retrieval by leveraging deep learning features rather than raw pixel or gradient statistics [S1].

## How it works
**Inputs:**
- A Target Image Query (TIQ) consisting of a pair of co-planar images aligned with primary axes [S1].
- A knowledge database containing image pairs from known volume datasets [S1].

**Outputs:**
- A ranked list of database images similar to the TIQ, used to retrieve corresponding transfer functions [S1].

**Data Structures:**
- **TIQ Image Pair:** Two 2D images extracted from the volume along the ray, aligned with the same primary axes [S1].
- **Database Image Pair:** Two 2D images from a known dataset, aligned with the same primary axes as the TIQ [S1].
- **Feature Vector:** A 4096-dimensional vector extracted from the CNN [S1].

**Algorithm:**
1. **Image Extraction:** Extract two co-planar images from the TIQ along the ray of interest [S1].
2. **Feature Extraction:** Process each image in the TIQ pair and the corresponding images in the database through a pre-trained AlexNet [S1].
3. **Similarity Measurement:** Calculate the Euclidean Distance (ED) between the CNN feature vectors of the TIQ images and the database images [S1].
4. **Ranking:** Rank database images based on the calculated similarity distances [S1].

**AlexNet Architecture Details:**
The method uses AlexNet, pre-trained on 1.2 million natural images from ImageNet [S1]. It consists of 7 trainable layers with 60 million parameters [S1]:
- **Conv1:** 96 kernels, size $11 \times 11$, stride 4. Input: $224 \times 224$. Output: $55 \times 55$. Followed by Max Pooling (stride 2) to $27 \times 27$ [S1].
- **Conv2:** 256 kernels, size $5 \times 5$. Input: $27 \times 27$. Output: $13 \times 13$. Followed by Max Pooling (stride 2) to $6 \times 6$ [S1].
- **Conv3:** 384 kernels, size $3 \times 3$. No pooling [S1].
- **Conv4:** 384 kernels, size $3 \times 3$. No pooling [S1].
- **Conv5:** 256 kernels, size $3 \times 3$. No pooling [S1].
- **FC6:** Fully Connected, 4096 dimensions [S1].
- **FC7:** Fully Connected, 4096 dimensions. This layer's output is used as the feature vector [S1].
- **FC8:** Fully Connected, 1000 dimensions (classification layer, not used for retrieval) [S1].

**Formula:**
The image similarity distance $D$ between a TIQ image feature $\mathbf{f}_{qi}$ and a database image feature $\mathbf{f}_{ci}$ is the Euclidean Distance:
$$ D(\mathbf{f}_{qi}, \mathbf{f}_{ci}) = \sqrt{\sum_{i=1}^{4096} (f_{qi,i} - f_{ci,i})^2} $$
where $\mathbf{f}_{qi}$ and $\mathbf{f}_{ci}$ are the 4096-dimensional feature vectors from FC7 [S1].

**Parameters:**
- **Network:** AlexNet [S1].
- **Pre-training Data:** ImageNet (1.2 million natural images) [S1].
- **Feature Dimension:** 4096 (from FC7) [S1].
- **Input Image Size:** $224 \times 224$ pixels [S1].

**Edge Cases and Pitfalls:**
- **Medical vs. Natural Domain:** AlexNet was selected because deeper networks (GoogleNet, ResNet) learned data-specific features relevant to general images, making them less generalizable to medical images [S1].
- **Intensity Ambiguity:** This method is specifically chosen to handle SOIs with similar intensity values but different spatial structures (e.g., liver, artery, kidney) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def preprocess_for_alexnet(image_2d):
    """Resizes image to 224x224 and normalizes using ImageNet mean and standard deviation [G]."""
    resized = np.array(Image.fromarray(image_2d).resize((224, 224)))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    return (resized.astype(np.float32) / 255.0 - mean) / std

def extract_cnn_features(image_2d, weights):
    """Extracts the 4096-dimensional feature vector from FC7 of AlexNet [S1]."""
    x = preprocess_for_alexnet(image_2d)
    # Conv1: 96 kernels, 11x11, stride 4 -> 55x55x96
    x = np.conv2d(x, weights['conv1'], stride=4, padding=0)
    x = np.max_pool2d(x, kernel_size=2, stride=2)
    # Conv2: 256 kernels, 5x5 -> 13x13x256
    x = np.conv2d(x, weights['conv2'], stride=1, padding=0)
    x = np.max_pool2d(x, kernel_size=2, stride=2)
    # Conv3-5: 384, 384, 256 kernels, 3x3, no pooling
    x = np.conv2d(x, weights['conv3'], stride=1, padding=0)
    x = np.conv2d(x, weights['conv4'], stride=1, padding=0)
    x = np.conv2d(x, weights['conv5'], stride=1, padding=0)
    # Flatten and FC6 -> FC7
    x = x.flatten()
    x = np.dot(x, weights['fc6'])
    x = np.dot(x, weights['fc7'])
    return x

def retrieve_similar_images(tiq_image_pair, database_image_pairs, weights):
    """Retrieves similar images from the database using CNN features [S1]."""
    tiq_features = [extract_cnn_features(img, weights) for img in tiq_image_pair]
    distances = []
    for db_img1, db_img2 in database_image_pairs:
        db_features = [extract_cnn_features(img, weights) for img in [db_img1, db_img2]]
        # Compare each TIQ image with the corresponding DB image aligned with the same primary axes [S1]
        dist1 = np.sqrt(np.sum((tiq_features[0] - db_features[0]) ** 2))
        dist2 = np.sqrt(np.sum((tiq_features[1] - db_features[1]) ** 2))
        total_distance = dist1 + dist2
        distances.append((db_img1, db_img2, total_distance))
    ranked_results = sorted(distances, key=lambda x: x[2])
    return ranked_results
```

## Operating characteristics
- **Time Complexity:** Depends on the number of database images $N$ and the cost of the CNN forward pass. Each comparison requires two forward passes through AlexNet (one for each image in the pair) and a 4096-dimensional Euclidean distance calculation [S1].
- **Memory Complexity:** Requires storing the pre-trained AlexNet model weights and the feature vectors of the database images if pre-computed [S1].
- **Performance:** AlexNet achieved an average recall of 0.719 on medical images, outperforming GoogleNet and ResNet [S1].
- **Strengths:** Provides regional image semantics (shapes, textures, spatial relationships) which differentiates SOIs with similar intensity values [S1].
- **Limitations:** Relies on a pre-trained model from natural images, which may not perfectly capture medical image characteristics, though it was found to be more generalizable than deeper networks [S1].
- **When to use:** When intensity-based retrieval fails to distinguish between SOIs with similar intensity profiles but different spatial structures (e.g., liver, artery, kidney) [S1].

## Background
Originated in the work of Younhyun Jung et al. (2024) for transfer function design in medical volume data using a knowledge database [S1]. The method is part of a two-stage retrieval approach that combines CNN-based image matching with intensity profile similarity (DTW) [S1]. AlexNet was selected over deeper networks (GoogleNet, ResNet) due to its higher average recall (0.719) on medical images, attributed to deeper networks learning too much data-specific feature information from natural images [S1].

## Sources
[S1] A Transfer Function Design for Medical Volume Data Using a Knowledge Database Based on Deep Image and Primitive Intensity Profile Features Retrieval, https://doi.org/10.1007/s11390-024-3419-7, fetched 2026-10-27
