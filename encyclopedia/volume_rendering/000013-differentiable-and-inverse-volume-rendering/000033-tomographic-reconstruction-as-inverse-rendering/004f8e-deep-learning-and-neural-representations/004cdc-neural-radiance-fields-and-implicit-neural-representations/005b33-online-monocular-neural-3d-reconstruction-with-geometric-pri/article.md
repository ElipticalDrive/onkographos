# Online Monocular Neural 3D Reconstruction with Geometric Priors

Also called: MonoNeuralFusion, MonoNeuralFusion Online Pipeline, Online Reconstruction System

## Overview
Online Monocular Neural 3D Reconstruction with Geometric Priors (MonoNeuralFusion) is an incremental surface mapping system that reconstructs 3D geometry from monocular RGB sequences by maintaining and refining a sparse feature volume [S1, unofficial]. It solves the problem of real-time, high-fidelity 3D reconstruction from single-camera video by decoupling the pipeline into a parallel mapping thread for sparse volume construction and an optimization thread for differentiable volume rendering refinement [S1, unofficial]. Unlike offline methods that require full scene data or dense voxel grids (e.g., Atlas), MonoNeuralFusion operates online with a sliding window of keyframes, leveraging geometric priors (predicted normals) to significantly improve normal consistency and surface coherence compared to other online volumetric fusion approaches like NeuralRecon and TransformerFusion [S1, unofficial].

## How it works
The method combines a Neural Implicit Surface Representation (NISR) with an online reconstruction pipeline. The NISR uses a 2D CNN encoder (MnasNet) and 3D sparse CNN to map image features to a 3D field, while the online system manages the incremental update and optimization of this field [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** Monocular RGB video sequence; camera intrinsic and extrinsic parameters for each frame.
*   **Outputs:** Incremental surface mesh (extracted via Marching Cubes); refined scene representation parameters.

### Data Structures
*   **Keyframe Database:** Stores selected keyframes, their poses, and predicted normal maps.
*   **Sparse Feature Volume:** A 3D grid storing multi-level image features extracted from keyframes. The volume is sparse, containing features only in regions observed by the sliding window of keyframes [S1, unofficial].
*   **Scene Representation ($f_\omega$):** A neural network mapping 3D coordinates to density/color or surface properties. Initialized from a zero-mean Gaussian distribution [S1, unofficial].

### Parameters
*   **$\tau_d = 0.1$:** Distance threshold for keyframe selection.
*   **$\tau_a = 15^\circ$:** Rotation angle threshold for keyframe selection.
*   **$K = 9$:** Size of the sliding window for constructing the sparse feature volume.
*   **$B = 9$:** Number of optimization keyframes selected per loop.
*   **$M = 512$:** Number of pixels sampled on each optimization keyframe.
*   **$N_c = 16$:** Number of coarse sampling points per ray (online).
*   **$N_i = 16$:** Number of importance sampling points per ray (online).
*   **$T = 100$:** Number of iterations for one online optimization loop.
*   **$\lambda_n = 0.05$:** Weight for normal loss in volume rendering optimization.
*   **Fine-tuning parameters:** $N_c = N_i = 32$, $T = 5,000$ iterations [S1, unofficial].

### Steps

#### 1. NISR Training (Pre-processing)
Before online reconstruction, the Neural Implicit Surface Representation (NISR) is trained on a dataset (e.g., ScanNet) to learn the mapping from 2D image features to 3D geometry.
1.  **Encoder:** Use MnasNet to extract multi-level 2D image features [S1, unofficial].
2.  **3D Processing:** Apply 3D sparse CNN to process features [S1, unofficial].
3.  **Loss Function:** Minimize a composite loss during training:
    $$ \mathcal{L}_{total} = \lambda_{lo} \mathcal{L}_{l1} + \lambda_s \mathcal{L}_{smooth} + \lambda_n \mathcal{L}_{normal} + \lambda_e \mathcal{L}_{edge} + \lambda_f \mathcal{L}_{flood} $$
    With weights: $\lambda_{lo} = 0.8$, $\lambda_s = 1.0$, $\lambda_n = 1.0$, $\lambda_e = 0.25$, $\lambda_f = 0.001$ [S1, unofficial].
4.  **Clamping:** Apply a clamp threshold $\tau = 0.2$ to depth predictions [S1, unofficial].
5.  **Optimizer:** Adam with learning rate $0.001$ [S1, unofficial].

#### 2. Online Reconstruction Pipeline
The system runs two parallel threads: Mapping and Optimization.

**Mapping Thread:**
1.  **Input:** Receive incoming RGB frame with pose.
2.  **Keyframe Selection:** Check if the current frame is a keyframe. Select as keyframe if:
    $$ \text{distance}(current, last\_keyframe) > \tau_d \quad \text{OR} \quad \text{rotation\_angle}(current, last\_keyframe) > \tau_a $$
    [S1, unofficial].
3.  **Normal Prediction:** If selected as a keyframe, predict the normal map using the Omnidata model [S1, unofficial].
4.  **Database Update:** Insert the keyframe and its normal map into the Keyframe Database.
5.  **Sliding Window Check:** Maintain a sliding window of the most recent keyframes. If the window size reaches $K=9$:
    *   Use all images in the window and their camera parameters to construct the **Sparse Feature Volume**.
    *   Apply **Marching Cubes** to the current Sparse Feature Volume to extract and output the underlying surface mesh.
    *   Update the Keyframe Database (remove oldest if necessary to maintain window size) [S1, unofficial].

**Optimization Thread:**
1.  **Loop:** Run continuously in parallel with the Mapping Thread.
2.  **Selection:** Select $B=9$ optimization keyframes from the Keyframe Database.
3.  **Sampling:** Randomly sample $M=512$ pixels on each of the $B$ selected keyframes.
4.  **Volume Rendering Optimization:**
    *   For each sampled pixel, cast a ray into the scene.
    *   Sample $N_c=16$ points for coarse sampling and $N_i=16$ points for importance sampling along the ray [S1, unofficial].
    *   Compute the rendered color/depth and compare with the ground truth pixel.
    *   Compute the loss including a normal consistency term weighted by $\lambda_n = 0.05$ [S1, unofficial].
    *   Update the scene representation parameters $f_\omega$ using the Adam optimizer for $T=100$ iterations [S1, unofficial].

#### 3. Per-Scene Fine-Tuning (Optional)
After the online process, or for specific high-fidelity requirements:
1.  Select the entire scene's keyframes.
2.  Sample $M=512$ pixels on each of $B=9$ images.
3.  Use $N_c = N_i = 32$ sampling points per ray.
4.  Optimize the scene representation for $T=5,000$ iterations [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from collections import deque

class MonoNeuralFusion:
    def __init__(self, tau_d=0.1, tau_a=15.0, K=9, B=9, M=512, Nc=16, Ni=16, T=100):
        self.tau_d = tau_d
        self.tau_a = tau_a
        self.K = K
        self.B = B
        self.M = M
        self.Nc = Nc
        self.Ni = Ni
        self.T = T
        
        self.keyframe_db = []  # List of dicts: {'rgb': img, 'pose': pose, 'normal': normal}
        self.sliding_window = deque(maxlen=K)
        self.sparse_feature_volume = None
        self.scene_rep = None  # f_w, initialized randomly from zero-mean Gaussian
        
        # Pre-trained components
        self.encoder = MnasNet()
        self.normal_predictor = OmnidataModel()
        self.sparse_cnn = SparseCNN()
        self.renderer = DifferentiableVolumeRenderer()
        self.marching_cubes = MarchingCubesExtractor()
        self.optimizer = Adam(self.scene_rep.parameters(), lr=0.001)

    def is_keyframe(self, current_frame, last_keyframe):
        dist = np.linalg.norm(current_frame['pose'] - last_keyframe['pose'])
        rot_angle = rotation_angle(current_frame['pose'], last_keyframe['pose'])
        return dist > self.tau_d or rot_angle > self.tau_a

    def mapping_thread_step(self, current_frame):
        # 1. Check if keyframe
        last_kf = self.keyframe_db[-1] if self.keyframe_db else None
        if last_kf is None or self.is_keyframe(current_frame, last_kf):
            # 2. Predict Normal
            normal_map = self.normal_predictor(current_frame['rgb'])
            
            # 3. Update Database
            kf_entry = {
                'rgb': current_frame['rgb'],
                'pose': current_frame['pose'],
                'normal': normal_map
            }
            self.keyframe_db.append(kf_entry)
            
            # 4. Sliding Window Logic
            self.sliding_window.append(kf_entry)
            
            if len(self.sliding_window) == self.K:
                # 5. Construct Sparse Feature Volume
                self.sparse_feature_volume = self.construct_sparse_volume(self.sliding_window)
                
                # 6. Extract Mesh
                mesh = self.marching_cubes(self.sparse_feature_volume)
                return mesh
        return None

    def construct_sparse_volume(self, window_frames):
        # Extract features using MnasNet
        features = [self.encoder(frame['rgb']) for frame in window_frames]
        # Project features to 3D space using poses and intrinsic parameters
        # Apply 3D Sparse CNN
        volume = self.sparse_cnn(features, window_frames)
        return volume

    def optimization_thread_step(self):
        if len(self.keyframe_db) < self.B:
            return
        
        # 1. Select B frames
        selected_frames = self.select_optimization_frames(self.keyframe_db, self.B)
        
        # 2. Sample Pixels
        pixel_samples = []
        for frame in selected_frames:
            pixels = random_sample_pixels(frame['rgb'], self.M)
            pixel_samples.append((frame, pixels))
            
        # 3. Optimize Scene Representation
        for _ in range(self.T):
            loss = 0.0
            for frame, pixels in pixel_samples:
                # Render for sampled pixels
                rendered_color, rendered_depth = self.renderer.render(
                    self.scene_rep, frame['pose'], pixels, 
                    Nc=self.Nc, Ni=self.Ni
                )
                
                # Compute Loss (Color/Depth + Normal Consistency)
                # Normal consistency uses the predicted normal from the frame
                frame_loss = self.compute_loss(rendered_color, rendered_depth, frame, pixels)
                loss += frame_loss
                
            # Update parameters
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def select_optimization_frames(self, db, count):
        # Simple selection: take the last B frames or random subset
        # Source implies selecting B frames from the database
        return db[-count:]

    def compute_loss(self, rendered_color, rendered_depth, frame, pixels):
        # Color/Depth loss
        l1_loss = np.mean(np.abs(rendered_color - frame['rgb'][pixels]))
        # Normal consistency loss
        # Compare rendered normals (from depth/geometry) with predicted normal map
        predicted_normals = frame['normal'][pixels]
        # Estimate normals from rendered depth or use implicit gradient
        rendered_normals = estimate_normals_from_depth(rendered_depth)
        normal_loss = np.mean(1 - np.dot(rendered_normals, predicted_normals))
        
        # Weighted sum
        total_loss = l1_loss + 0.05 * normal_loss
        return total_loss

    def fine_tune(self, all_frames):
        # Per-scene fine-tuning
        Nc_fine = 32
        Ni_fine = 32
        T_fine = 5000
        
        for _ in range(T_fine):
            loss = 0.0
            for frame in all_frames:
                pixels = random_sample_pixels(frame['rgb'], self.M)
                rendered_color, rendered_depth = self.renderer.render(
                    self.scene_rep, frame['pose'], pixels,
                    Nc=Nc_fine, Ni=Ni_fine
                )
                frame_loss = self.compute_loss(rendered_color, rendered_depth, frame, pixels)
                loss += frame_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
```

## Operating characteristics
*   **Time Complexity:** The online system runs in real-time relative to the input frame rate. The mapping thread processes each frame in ~61.48ms for normal prediction and ~34.35ms for feature volume construction per local fragment (9 keyframes) on an Nvidia RTX 3090 [S1, unofficial]. The optimization thread runs in parallel, refining the model over $T=100$ iterations per loop.
*   **Memory Complexity:** Uses a **sparse** feature volume, which is significantly more memory-efficient than dense voxel grids used by methods like Atlas. The sparsity is determined by the sliding window of keyframes [S1, unofficial].
*   **Performance:** On the TUM RGB-D dataset, the method achieves a Chamfer distance of 0.107, F-score of 0.375, and Normal Consistency of 0.806 [S1, unofficial]. It outperforms online methods like NeuralRecon and TransformerFusion in F-score and Normal Consistency, and achieves comparable recall to the offline method Atlas [S1, unofficial].
*   **Strengths:** Real-time online reconstruction; high normal consistency due to geometric priors; memory efficient via sparse volumes; globally coherent reconstruction.
*   **Limitations:** Requires accurate camera poses (assumed provided); performance depends on the quality of the pre-trained NISR and normal predictor; fine-tuning takes less than 9 minutes but is still required for high fidelity [S1, unofficial].
*   **When to use:** Monocular SLAM or reconstruction tasks where real-time feedback is needed and geometric accuracy (normals) is critical.
*   **When not to use:** When dense, offline reconstruction is acceptable and computational resources for parallel threads are limited; when camera poses are not available.

## Background
MonoNeuralFusion was introduced in the paper "MonoNeuralFusion: Online Monocular Neural 3D Reconstruction with Geometric Priors" (2022) [S1, unofficial]. It builds upon the principles of Neural Radiance Fields and Implicit Neural Representations, specifically adapting them for online, incremental reconstruction. The method addresses the limitations of previous online volumetric fusion methods (like NeuralRecon) which often suffer from poor normal consistency and surface artifacts. By integrating geometric priors (predicted normals) into the volume rendering optimization, it achieves higher quality surface reconstructions comparable to offline methods while maintaining online capabilities. The system is evaluated on datasets like ScanNet and TUM RGB-D [S1, unofficial].

## Sources
[S1] MonoNeuralFusion: Online Monocular Neural 3D Reconstruction with Geometric Priors, https://doi.org/10.48550/arxiv.2209.15153, fetched 2026-10-29 (unofficial)
