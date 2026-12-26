# Sort-first Parallel Rendering

Also called: Sort-First Parallel Rendering Architecture, Sort-first rendering, WireGL-like architecture

## Overview
Sort-first parallel rendering is a distributed volume rendering strategy where the viewport is decomposed into spatial tiles, and each process or node is responsible for rendering a specific part of the image [S1][S3, unofficial]. Unlike sort-last approaches that require a final compositing pass to merge results from object-parallel distributions, sort-first rendering eliminates the need for compositing because each process generates a complete, non-overlapping section of the final image [S1]. This method functions ident to the WireGL architecture, sorting data from an object-parallel distribution to an image-parallel distribution early in the pipeline [S4, unofficial].

## How it works
The method relies on image-space decomposition combined with dynamic load balancing to address the computational variance inherent in volume rendering [S3, unofficial].

**Inputs and Outputs**
- **Input:** A volumetric dataset (often managed via a bricking approach for scalability [S3, unofficial]), a camera frustum, and a viewport decomposition map assigning tiles to render nodes.
- **Output:** A composite image formed by reassembling the tiles rendered by individual nodes [S4, unofficial].

**Data Structures**
- **Tile Map:** A structure mapping screen coordinates (tiles) to specific render nodes. Each readback SPU is configured at startup to know where its tiles should end up in the final display [S4, unofficial].
- **Bricks:** The volumetric data is partitioned into bricks to improve data scalability, addressing the weak point of sort-first decompositions regarding large datasets [S3, unofficial].
- **Streams:** Graphics commands are serialized into streams by intermediate servers before being passed to the readback stage [S4, unofficial].

**Steps**
1. **Viewport Decomposition:** The viewport is divided into tiles. A dynamic load balancing algorithm reorganizes this decomposition based on per-pixel cost estimation to balance computational load between render nodes [S3, unofficial].
2. **Data Preloading:** To exploit frame-to-frame coherence, a caching strategy preloads data close to the current frustum of each render node [S3, unofficial].
3. **Stream Sorting:** The tilesort SPU sorts the incoming command streams into tiles [S4, unofficial].
4. **Serialization:** Each intermediate server serializes its incoming streams and passes the result to the readback SPU [S4, unofficial].
5. **Rendering:** The readback SPU, which inherits from the render SPU, renders the streams on locally housed graphics hardware [S4, unofficial].
6. **Frame Extraction:** At the end of the frame, the readback SPU provides its own implementation of `SwapBuffers` to extract the framebuffer [S4, unofficial].
7. **Data Transmission:** The extracted pixel data is passed to a send SPU using `glDrawPixels` [S4, unofficial].
8. **Reassembly:** The send SPU transmits the pixel data to a final server for tile reassembly. The coordinates for reassembly are passed to the send SPU using `glRasterPos` [S4, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sort_first_rendering_pipeline(dataset, viewport, nodes):
    # 1. Decompose viewport into tiles and assign to nodes based on cost estimation
    tile_map = dynamic_load_balance(viewport, nodes, dataset)
    
    # 2. Preload data for each node based on frustum proximity
    for node in nodes:
        preload_data(node, tile_map[node], dataset)
        
    # 3. Sort command streams into tiles
    sorted_streams = tilesort_spu(viewport, tile_map)
    
    # 4. Serialize streams at intermediate servers
    serialized_streams = []
    for stream in sorted_streams:
        serialized_streams.append(serialize(stream))
        
    # 5. Render tiles on local hardware
    rendered_tiles = []
    for i, node in enumerate(nodes):
        # Readback SPU renders the stream
        tile_image = readback_spu.render(serialized_streams[i])
        
        # 6. Extract framebuffer
        framebuffer = readback_spu.swap_buffers()
        
        # 7. Pass pixel data to send SPU
        send_spu = node.send_spu
        send_spu.gl_draw_pixels(framebuffer)
        
        # 8. Transmit to final server with coordinates
        coordinates = tile_map[node].coordinates
        send_spu.gl_raster_pos(coordinates)
        send_spu.transmit(framebuffer)
        
        rendered_tiles.append(framebuffer)
        
    # 9. Reassemble tiles at final server
    final_image = reassemble_tiles(rendered_tiles, tile_map)
    return final_image
```

**Parameters**
- **Step Size Multiplier:** In evaluations, empty space skipping used a multiple of the normal step size (e.g., $n=6$) [S2].
- **Opacity Threshold:** Early ray termination (ERT) stops integration when opacity exceeds a threshold (e.g., 99%) [S2].
- **Display Nodes:** A typical setup may use five display nodes, each driving one projector [S2].

**Edge Cases and Pitfalls**
- **Load Balancing:** The method exhibits load-balancing issues when moving the viewport, as data needs to be moved between different processes [S1].
- **Ordering Constraints:** Unlike sort-first, sort-last architectures cannot guarantee ordering constraints between clients [S4, unofficial].

## Operating characteristics
- **Time Complexity:** Dependent on the per-pixel cost estimation and the dynamic load balancing algorithm [S3, unofficial].
- **Memory Complexity:** Improved data scalability is achieved through a bricking approach [S3, unofficial].
- **Strengths:** Eliminates the compositing bottleneck found in other parallel volume rendering approaches [S1]. It is preferable for parallelizing algorithms that depend on ray coherence, such as visibility culling or volumetric shadows [S3, unofficial].
- **Limitations:** Load balancing is difficult during viewport movement due to data migration requirements [S1].
- **Performance:** Demonstrated interactive frame rates on a distributed GPU-cluster (32 nodes) for large datasets (e.g., Visible Male data set: $2048 \times 1024 \times 1878$) [S3, unofficial].

## Background
Sort-first parallel rendering was published in IEEE Transactions on Visualization and Computer Graphics in 2011 [S3, unofficial]. It is based on the WireGL architecture, which functions identically to the sort-first graphics architecture described in Chromium [S4, unofficial]. The approach addresses the limitations of sort-last rendering by avoiding the compositing bottleneck [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Exploratory Performance Analysis and Tuning of Parallel Interactive Volume Visualization on Large Displays, https://doi.org/10.2312/eurovisshort.20151118, fetched 2026-10-26
[S3] Volume Rendering, https://cg.ivd.kit.edu/publications/2015/marco/VolumeRendering.pdf, fetched 2026-10-28 (unofficial)
[S4] Chromium: A Stress-Processing Framework for Interactive Rendering on Clusters, https://digital.library.unt.edu/ark:/67531/metadc741962/?q=parallel volume rendering, fetched 2026-10-29 (unofficial)
