# Multi-Pass and Compositing Techniques
## Overview
Multi-Pass and Compositing Techniques decompose the volume rendering pipeline into sequential rendering stages to optimize performance and enable complex optical effects that are difficult to achieve in a single shader pass [G]. This family solves the limitations of early GPU hardware (lack of dynamic flow control) and modern architectural bottlenecks by decoupling ray intersection, light transport, and compositing into specialized passes [G]. Unlike single-pass methods that integrate all logic into one loop, these techniques persist intermediate state (e.g., ray boundaries, attenuation, accumulation buffers) in 2D textures between passes [G].
## Shared principles
All methods in this family share the following core mechanism:
1. **State Persistence**: Intermediate rendering state is written to 2D textures (render targets) after each pass and read in subsequent passes [G].
2. **Decoupling**: Distinct physical or logical operations are isolated into separate passes [G].
3. **Hardware Blending**: Many techniques rely on hardware-supported blending modes (e.g., 'over', 'under', additive) to accumulate values across passes, avoiding the need for complex atomic operations or conditional shader logic [G].
4. **Geometry Proxy**: Slicing or proxy geometry (e.g., slice planes, bounding box faces) is often used to drive the rendering passes, allowing the GPU rasterizer to handle ray intersection logic implicitly [G].
## Subtopics

### [Image-Order Volumetric Compositing](1390-image-order-volumetric-compositing.md)
Proposed by Marc Levoy and originally implemented on the PIXEL-PLANES 5 hardware, this framework pre-processes scalar data into separate color and opacity arrays to decouple optical property definition from ray-casting integration [G]. It enables efficient empty space skipping and occlusion culling for real-time performance [G]. It differs from multi-pass techniques by performing compositing in a single integrated ray-casting loop after preprocessing, rather than across multiple rasterization events [G].

### [Two-pass and Multi-pass Techniques](6224-two-pass-and-multi-pass-techniques.md)
Decomposes the pipeline into $N \ge 2$ passes using 2D textures to persist intermediate state. It differs from single-pass methods by introducing data dependencies between passes and from Image-Order Compositing by explicitly managing state persistence across distinct rasterization events [G].

### [Compositing and Output Generation](13463-compositing-and-output-generation.md)
Defines the final stage of direct volume ray casting, aggregating discrete samples into a 2D image pixel. It differs from MIP techniques by explicitly tracking opacity and transmittance for alpha blending, preserving depth cues [G].

### [Hybrid Techniques](21574-hybrid-techniques.md)
Integrates aspects of both image-order and object-order processing to balance computational efficiency and rendering accuracy [G]. These multi-stage approaches typically begin with an object-order traversal to exploit spatial coherence in the volume data, followed by image-order refinement to ensure precise ray integration and compositing [G]. By combining these paradigms, hybrid methods reduce the overhead of pure ray casting while maintaining flexibility in handling complex viewing transformations [G].

## Background
The concept of image-order compositing was originally proposed by Marc Levoy and implemented on the PIXEL-PLANES 5 hardware [G]. This approach solved the problem of generating high-quality composite projections by decoupling optical property definition from ray-casting integration [G]. Multi-pass techniques emerged to address the limitations of early GPU hardware, such as the lack of dynamic flow control, by optimizing performance through decoupled stages [G].
## Sources
