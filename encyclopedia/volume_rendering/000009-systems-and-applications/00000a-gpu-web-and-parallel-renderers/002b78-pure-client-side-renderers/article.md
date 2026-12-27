# Pure client-side renderers
Also called: Fat client volume rendering, Visualization software publishing
## Overview
Pure client-side renderers execute the entire visualization pipeline locally within the user's browser, requiring only a file server for data retrieval rather than a dedicated rendering backend [S1, unofficial]. This approach tightens the user-visualization loop and reduces server demands, distinguishing it from server-side or hybrid systems that offload computation to remote clusters [S2, unofficial].
## Shared principles
Builds on the shared principles of [GPU, web and parallel renderers](50-gpu-web-and-parallel-renderers.md) [G].
## Subtopics

### [WebSplatter](1741-websplatter.md)
Renders 3D Gaussian Splatting (3DGS) scenes directly in web browsers using the WebGPU API. It solves memory constraints and sorting bottlenecks by replacing spin-wait-based sorting with a wait-free GPU-based radix sort, ensuring the system never becomes sort-bound. Unlike ClearView, it uses splatting rather than explicit geometry, and unlike Web-Based Volume Rendering, it executes entirely in the browser. When to choose it: For real-time 3DGS visualization on diverse web devices where memory and sorting bottlenecks are critical [1741-websplatter.md].

### [ClearView (Unified) Renderer](2460-clearview-unified-renderer.md)
A 3-pass WebGL2 renderer for unstructured hexahedral meshes that replaces Shader Storage Buffer Objects (SSBOs) with `image2D` textures to enable pure client-side rendering. It uses a Parallel Prefix List (PPLL) structure to gather, sort, and alpha-blend face fragments, supporting both wireframe and scalar field visualization. Unlike WebSplatter, it renders explicit geometry faces via rasterization with atomic insertion into a texture-based linked list. When to choose it: For unstructured hexahedral mesh visualization requiring explicit geometry rendering and scalar field support in WebGL2 [2460-clearview-unified-renderer.md].

### [Web-Based Volume Rendering](5039-web-based-volume-rendering.md)
Visualizes volume data from remote supercomputers via the World Wide Web. It differs from pure client-side renderers by offloading the rendering computation to a dedicated remote server backend rather than executing it entirely within the browser. When to choose it: For interactive exploration of large-scale volume data from remote supercomputers where client hardware is insufficient [5039-web-based-volume-rendering.md].

### Pure Client-Side Rendering
A networked approach where the entire visualization software is transmitted to the client in advance and runs locally (e.g., as a Java applet), reducing server demands and tightening the user-visualization loop [S2, unofficial]. A major pitfall is that it requires huge amounts of raw volume data to be transmitted and processed at the client [S2, unofficial].

## Background
The term refers to systems that only require a file server as a backend, avoiding the need to compute gradients on the client or rely on a dedicated rendering backend [S1, unofficial]. This category includes tools like Viv, a WebGL-based library for biomedical data visualization, and Neuroglancer, which uses a bricked multi-resolution hierarchy for large-scale volumetric data [S1, unofficial]. Historically, this approach is known as visualization software publishing or a fat client solution, contrasting with thin client schemes [S2, unofficial].
## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
