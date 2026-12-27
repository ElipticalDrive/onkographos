# Pure client-side renderers

Also called: Fat client volume rendering, Visualization software publishing

## Overview
Pure client-side renderers visualize volumetric data by executing all rendering computations within the user's web browser, requiring only a file server as a backend to serve the data and application code [S1, unofficial]. This approach contrasts with server-side rendering by reducing server computational demands, though it requires transmitting the entire visualization software and raw volume data to the client in advance [S2, unofficial], and differs from siblings like [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md) by relying entirely on local hardware resources [G].

## Shared principles

## Subtopics

### [WebSplatter](1741-websplatter.md)
WebSplatter is a pure client-side renderer for 3D Gaussian Splatting (3DGS) that operates entirely within web browsers via the WebGPU API. It addresses high latency, micro-stuttering, and hardware incompatibility in existing web-based 3DGS viewers by replacing CPU-bound and spin-wait-based sorting with a wait-free, GPU-based radix sort. Unlike its siblings, which often rely on WebGL or naive WebGPU ports that crash on mobile devices or suffer from significant jitter, WebSplatter ensures stable, low-variance rendering across high-end desktops, integrated graphics, and mobile phones. Builds on the shared principles of [GPU, web and parallel renderers](50-gpu-web-and-parallel-renderers.md).

### [ClearView (Unified) Renderer](2460-clearview-unified-renderer.md)
ClearView (Unified) is a 3-pass WebGL2 renderer for unstructured hexahedral meshes that uses a Parallel Prefix List (PPLL) to render wireframes and scalar fields entirely on the GPU. It solves the problem of rendering complex unstructured grids in the browser by replacing CPU-side sorting and buffer management with GPU atomic operations and texture-based data storage, adapting a desktop C++ architecture for WebGL2 constraints. It differs from [WebSplatter](1741-websplatter.md) by using explicit geometry (faces/edges) rather than splatting, and from [Web-Based Volume Rendering](5039-web-based-volume-rendering.md) by focusing on mesh wireframe/scalar visualization rather than ray-casted volumetric integration.

### [Web-Based Volume Rendering](5039-web-based-volume-rendering.md)
Web-Based Volume Rendering is a system for visualizing volume data from remote supercomputers via the World Wide Web, integrating parallel volume rendering algorithms with web software for remote access and interactive control. It solves the problem of making high-performance visualization accessible to users without dedicated local hardware by offloading the rendering computation to remote servers while using the browser for interaction. Builds on the shared principles of [GPU, web and parallel renderers](50-gpu-web-and-parallel-renderers.md). Unlike pure client-side renderers that rely only on a file server and perform all rendering in the browser, this approach utilizes a dedicated rendering backend to handle the computational load, addressing network latency and performance constraints of early web environments.

### Pure Client-Side Rendering
A networked approach where the entire visualization software is transmitted to the client in advance and runs locally (e.g., as a Java applet), reducing server demands and tightening the user-visualization loop [S2, unofficial]. Requires huge amounts of raw volume data to be transmitted and processed at the client [S2, unofficial].

## Background
The concept of pure client-side rendering emerged as a response to the limitations of server-side rendering, particularly regarding network latency and server resource constraints [G]. Early implementations, such as those described in [S2, unofficial], utilized "visualization software publishing" where the entire software stack was delivered to the client, often via Java applets. This "fat client" solution allowed for interactive exploration without local installation but required significant data transmission [S2, unofficial]. Modern implementations, as detailed in [S1, unofficial], leverage WebGL and WebGPU to perform direct volume rendering (DVR) and splatting directly in the browser, utilizing tools like Neuroglancer for large-scale data visualization via bricked multi-resolution hierarchies [S1, unofficial]. This shift enables real-time interaction without the need for dedicated rendering backends, relying instead on the client's GPU capabilities [G].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
