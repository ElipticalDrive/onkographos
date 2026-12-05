# UE4-NeRF


## Overview
UE4-NeRF is a neural rendering system designed for the real-time interactive rendering of large-scale 3D scenes, such as industrial parks and farmlands, by integrating Neural Radiance Fields (NeRF) with the Unreal Engine 4 (UE4) rasterization pipeline [S1]. Unlike standard NeRF implementations that rely on ray-marching or those limited to grid structures like Block-NeRF, UE4-NeRF partitions scenes into sub-NeRFs represented by textured polygonal meshes initialized from regular octahedra, enabling real-time performance at 4K resolution [S1]. It addresses the slow convergence of Mobile-NeRF on tilted surfaces and its inability to handle semi-transparent objects by optimizing mesh vertex positions and storing opacity in texture atlases [S1].

## How it works
UE4-NeRF operates by partitioning a large-scale scene into overlapping blocks, training a separate neural model for each block to generate textured polygonal meshes, and deploying these meshes into UE4 for real-time rasterization [S1].

### Inputs and Outputs
*   **Inputs:** Posed camera images (typically drone-captured, ~6000×4000 pixels) with GPS coordinates [S1].
*   **Outputs:** Textured polygonal meshes (LOD hierarchy) containing feature vectors and opacity maps; real-time rendered frames via UE4 [S1].

### Data Structures
1.  **Block Partition:** The scene is divided into blocks [S1]. Each training area is slightly larger than the corresponding scene area to create overlapping borders with neighbors for smooth transitions [S1].
2.  **Grid and Mesh:**
    *   A $128 \times 128 \times 128$ grid is initialized for each block [S1].
    *   Polygonal meshes are created by selecting the center point of each grid cell and its six neighbors (front, back, left, right, top, bottom) [S1].
    *   To handle tilted surfaces, a regular octahedron with 20 faces (8 exterior, 12 interior) is used instead of the Mobile-NeRF approach [S1].
    *   Vertex positions are continuously optimized during training [S1].
3.  **Texture Atlas:** Stores feature vectors and opacity information for the mesh faces [S1].
4.  **Neural Shader:** An MLP implemented as a High-Level Shading Language (HLSL) fragment shader in UE4 [S1].

### Network Architecture
The method uses an Encoder-Decoder network structure [S1].

**Encoder ($E$):**
*   **Input:** Positional information $p_i$ encoded using multi-resolution hash encoding (from Instant-NGP) [S1].
*   **Structure:** 4-layer MLP with dimensions $32 \times 64$, $64 \times 64$, $64 \times 64$, $64 \times 8$ [S1].
*   **Output:** Opacity $\alpha_i$ and an 8-dimensional feature vector $M_i$ [S1].

**Decoder ($D$):**
*   **Input:** Feature vector $M_i$ and spherical harmonic coefficients $SH(d_i)$ derived from the viewing direction $d_i$ [S1].
*   **Structure:** 3-layer MLP with dimensions $17 \times 16$, $16 \times 16$, $16 \times 3$ [S1].
*   **Output:** Final color $c_i$ [S1].

The combined equations for a sampled point are:
$$ E(\text{hash}(p_i); \theta_E) \rightarrow M_i, \alpha_i $$
$$ D(M_i, SH(d_i); \theta_D) \rightarrow c_i $$

### Coordinate System and Scaling
*   **Coordinate System:** X-axis points East, Y-axis points South, Z-axis points Up [S1].
*   **Scale:** 100:1 conversion (UE4 units to real-world units) [S1].
*   **Pre-processing:** GPS-captured drone imagery is transformed to this coordinate system prior to modeling [S1].

### Training Procedure
1.  **Block Partitioning:** Partition the large scene into blocks [S1]. Train a coarse model for sub-region segmentation to capture terrain and building outlines [S1]. Filter images and use masks to exclude pixels outside the scene area [S1].
2.  **Initialization:** Initialize the $128 \times 128 \times 128$ grid and create the octahedral meshes [S1].
3.  **Optimization:**
    *   Optimize the parameters of the Encoder-Decoder network ($\theta_E, \theta_D$) and the vertex positions of the meshes simultaneously [S1].
    *   Use multi-resolution hash encoding for acceleration [S1].
    *   Implement computationally intensive portions using CUDA for GPU parallel computing [S1].
    *   Train for 80,000 epochs per block to achieve convergence [S1].
4.  **LOD Generation:** Train meshes with varying levels of detail (LOD) for different observation heights [S1]. Coarser meshes are used for higher observation heights to ensure real-time performance [S1].
5.  **Extraction:** Extract pre-rendered polygonal meshes at different LODs for the final rendering module [S1].

### Rendering Procedure
1.  **Integration:** Import the extracted textured polygonal meshes into UE4 [S1].
2.  **Shader Execution:** The UE4 rasterization pipeline renders the meshes [S1]. The HLSL fragment shader (the Decoder network) takes the feature vectors from the texture atlas and the view direction to output colors [S1].
3.  **LOD Selection:** Select the appropriate mesh LOD based on the camera's observation height [S1].
4.  **Scene Editing:** Traditional 3D models (.obj, .fbx) can be imported [S1]. UE4 handles occlusion, skipping neural shader computation for occluded regions [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# UE4-NeRF Implementation Steps

def initialize_block(block_id, scene_area):
    """
    Partition scene and initialize data structures for a single block.
    """
    # 1. Define block boundaries with overlap
    training_area = expand(scene_area, overlap_factor=0.1)
    
    # 2. Initialize Grid and Mesh
    grid_size = 128
    grid = create_grid(grid_size, grid_size, grid_size)
    
    # Create polygonal meshes using regular octahedra
    # Each cell center + 6 neighbors forms the connectivity
    meshes = []
    for cell in grid.cells:
        neighbors = get_6_neighbors(cell)
        octahedron = create_regular_octahedron(center=cell.center, neighbors=neighbors)
        meshes.append(octahedron)
        
    # 3. Initialize Neural Networks
    # Encoder: 4-layer MLP (32->64->64->64->8)
    encoder = MLP(layers=[32, 64, 64, 64, 8])
    # Decoder: 3-layer MLP (17->16->16->3)
    # Input dim: 8 (features) + 9 (SH coefficients for direction) = 17
    decoder = MLP(layers=[17, 16, 16, 3])
    
    # 4. Initialize Hash Encoding (Instant-NGP style)
    hash_encoding = MultiResolutionHashEncoding()
    
    return {
        'meshes': meshes,
        'encoder': encoder,
        'decoder': decoder,
        'hash_encoding': hash_encoding,
        'training_area': training_area
    }

def train_block(block_data, images, masks, epochs=80000):
    """
    Train the NeRF model for a specific block.
    """
    encoder = block_data['encoder']
    decoder = block_data['decoder']
    hash_encoding = block_data['hash_encoding']
    meshes = block_data['meshes']
    
    optimizer = Adam(params=list(encoder.parameters()) + list(decoder.parameters()))
    
    for epoch in range(epochs):
        # Sample rays from images associated with this block
        # Filter using masks to exclude pixels outside the scene area
        rays = sample_rays(images, masks, block_data['training_area'])
        
        loss = 0
        for ray in rays:
            # 1. Find intersection with mesh
            # Ray: r(t) = o + t*d
            intersection_point = find_intersection(ray.origin, ray.direction, meshes)
            
            if intersection_point is None:
                continue
                
            # 2. Encode position
            # Coordinate transform: GPS -> UE4 (X:East, Y:South, Z:Up, Scale 100:1)
            pos_ue4 = transform_to_ue4(intersection_point)
            encoded_pos = hash_encoding.encode(pos_ue4)
            
            # 3. Encode view direction
            # Use Spherical Harmonics (SH) for direction d
            sh_coeffs = compute_sh_coefficients(ray.direction, degree=3) # 9 coeffs
            direction_input = concatenate(sh_coeffs)
            
            # 4. Encoder Forward
            # Input dim: 32 (hash features)
            feature_vec, opacity = encoder(encoded_pos)
            
            # 5. Decoder Forward
            # Input dim: 8 (feature_vec) + 9 (sh_coeffs) = 17
            color = decoder(concatenate(feature_vec, direction_input))
            
            # 6. Compute Loss (e.g., MSE against ground truth pixel color)
            pixel_color = get_gt_color(ray)
            loss += mse(color, pixel_color)
            
            # 7. Backpropagate to update network weights AND mesh vertices
            # Vertex optimization is continuous during training
            loss.backward()
            optimizer.step()
            
        # Update mesh vertex positions based on gradients
        optimize_mesh_vertices(meshes, gradients)
        
    return encoder, decoder, meshes

def render_block_ue4(block_data, camera_pose):
    """
    Render the block using UE4 rasterization pipeline.
    """
    # 1. Select LOD based on camera height
    lod_meshes = select_lod(block_data['meshes'], camera_pose.height)
    
    # 2. Prepare Texture Atlas
    # Encode feature vectors and opacity into textures
    texture_atlas = encode_mesh_features(lod_meshes, block_data['encoder'])
    
    # 3. Deploy Neural Shader in UE4
    # The shader is the Decoder network implemented in HLSL
    ue4_scene = load_ue4_scene()
    ue4_scene.add_meshes(lod_meshes, texture_atlas)
    ue4_scene.set_fragment_shader(block_data['decoder'])
    
    # 4. Render
    # UE4 handles rasterization and occlusion culling
    frame = ue4_scene.render(camera_pose)
    
    return frame

def transform_to_ue4(world_coords):
    """
    Transform GPS/World coordinates to UE4 system.
    X: East, Y: South, Z: Up. Scale 100:1.
    """
    # Implementation depends on specific GPS projection
    # Placeholder for coordinate transformation logic
    ue4_x = world_east * 100
    ue4_y = world_south * 100
    ue4_z = world_up * 100
    return (ue4_x, ue4_y, ue4_z)
```

### Parameters
*   **Grid Size:** $128 \times 128 \times 128$ [S1].
*   **Octahedron Faces:** 20 total (8 exterior, 12 interior) [S1].
*   **Encoder Layers:** $32 \times 64$, $64 \times 64$, $64 \times 64$, $64 \times 8$ [S1].
*   **Decoder Layers:** $17 \times 16$, $16 \times 16$, $16 \times 3$ [S1].
*   **Training Hardware:** 1 Nvidia RTX 3090 GPU [S1].
*   **Training Iterations:** 80,000 epochs per block [S1].
*   **Training Time:** ~40 minutes per block on 1×RTX 3090 [S1].
*   **Total Training Time:** $1 \text{ hour} + (40 \text{ minutes} \times n/4)$ for $n$ blocks [S1].
*   **Rendering Resolution:** Up to 4K [S1].
*   **Frame Rate:** Up to 43 FPS at 4K (Level-1 mesh); 50 FPS at 2K (full scene); $\ge$70 FPS at 2K (individual blocks) [S1].

### Edge Cases and Pitfalls
*   **Tilted Surfaces:** Mobile-NeRF suffers from slow/unstable convergence on tilted surfaces; UE4-NeRF mitigates this by using regular octahedra and optimizing vertex positions [S1].
*   **Semi-transparent Objects:** Mobile-NeRF fails on transparent/semi-transparent objects (water, glass) due to opacity binarization [S1]. UE4-NeRF stores opacity in texture maps, allowing it to handle these materials, though semi-transparent objects (e.g., vegetation) increase computational overhead and reduce frame rates [S1].
*   **Pre-rendering Gaps:** Pre-rendering cannot capture rays from all viewing angles, potentially resulting in gaps or holes in the final scene [S1].
*   **Exposure Matching:** Consistent exposure matching with original images is difficult in UE4, causing evaluation metrics (PSNR/SSIM/LPIPS) to underestimate actual reconstruction quality [S1].
*   **Hardware Requirements:** Requires CUDA and NVIDIA GPUs [S1]. Rendering large scenes (square kilometers) incurs significant memory overhead, which increases with accuracy [S1].

## Operating characteristics
*   **Training Speed:** 1000× faster than Mobile-NeRF [S1].
*   **Rendering Performance:** Real-time rendering at 4K resolution with up to 43 FPS [S1].
*   **Memory Usage:** Significant memory overhead for large scenes (square kilometers); increasing accuracy amplifies memory consumption [S1].
*   **Strengths:** Real-time interactive rendering; handles large-scale scenes; supports scene editing (importing .obj/.fbx); handles semi-transparent objects better than Mobile-NeRF; accurate rendering of small objects and dense textures [S1].
*   **Limitations:** Requires NVIDIA GPUs/CUDA; pre-rendering artifacts (gaps/holes); exposure matching issues in UE4; semi-transparent objects reduce FPS [S1].
*   **Comparison:**
    *   vs. Mobile-NeRF: 1000× faster training; handles tilted surfaces and semi-transparent objects; higher FPS [S1].
    *   vs. Mega-NeRF: Faster training (40 mins/block vs 36h/block); higher FPS at higher resolutions (50 FPS at 2K vs 60 FPS at 800x800); less blur [S1].
    *   vs. Mip-NeRF: UE4-NeRF avoids noticeable blurriness on natural scenes and accurately renders small objects (e.g., power lines) [S1].
    *   vs. Block-NeRF: Suitable for various scene types (mountainous terrain), not just grid structures [S1].

## Background
UE4-NeRF was introduced in the paper "UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene" [S1]. It was developed to address the limitations of NeRF in real-time interactive rendering of large-scale scenes, such as those captured by drones for digital twins, VR, and the Metaverse [S1]. The method builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) principles but adapts them for rasterization in UE4 [S1]. It is used for real-time interactive rendering and scene editing of large-scale scenes, including farmland, construction sites, and industrial parks, and has been evaluated on the Mega-NeRF public dataset [S1].

## Sources
[S1] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29
