# Progressive Point Cloud Rendering

Also called: Progressive display, Progressive view mode

## Overview
Progressive Point Cloud Rendering is a technique where a point cloud is drawn in multiple passes over several frames, progressively increasing the density of visible points until the full dataset is displayed [S1, unofficial]. It breaks the rendering workload into smaller chunks across frames, allowing the viewer to see a coarse approximation immediately while the remaining points accumulate [S1, unofficial]. It differs from standard single-pass rendering by deferring the full resolution display across time, and from LOD-based methods by relying on temporal accumulation rather than geometric simplification [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A point cloud dataset (e.g., 10 planes of 1 million points each) [S1, unofficial].
- Input: A rendering context (Direct3D 11 used in source) [S1, unofficial].
- Output: A color buffer where points accumulate frame-by-frame [S1, unofficial].

**Data Structures:**
- `m_nDrawnPoint`: An integer tracking the number of points drawn in the current pass [S1, unofficial].
- `isEraseBackground`: A boolean flag controlling whether the render target is cleared [S1, unofficial].

**Steps:**
1. **Initialization**: Call `D3DGraphics::DrawBegin(isEraseBackground=false)` to prepare depth/stencil and render targets without clearing them, preserving the previous frame's points [S1, unofficial].
2. **Draw Call**: Render the next chunk of points using an enumerator (e.g., `PointListEnumeratorSampleModel`) [S1, unofficial].
3. **Check Completion**: After the draw call completes, check if there are remaining points to draw [S1, unofficial].
4. **Schedule Next Pass**: If points remain, schedule a timer event for 1 millisecond later to trigger the next draw call [S1, unofficial].
5. **Repeat**: On the subsequent frame, `DrawBegin` is called again with `isEraseBackground=false`, skipping `ClearRenderTargetView` and `ClearDepthStencilView` calls to accumulate points on top of previous frames [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class RenderContext:
    def draw_begin(self, is_erase_background):
        # Prepares depth/stencil and render targets
        if is_erase_background:
            # Clears render target and depth/stencil views
            pass
        # Resets drawn point counter as per source implementation
        self.drawn_point = 0

    def draw_point(self, point):
        # Renders a single point
        pass

    def schedule_timer_event(self, delay_ms, callback):
        # Schedules a callback after delay_ms
        pass

def progressive_render(point_cloud, total_points, render_context):
    drawn_count = 0
    chunk_size = 1000000  # Example chunk size based on source description

    def draw_pass():
        nonlocal drawn_count
        render_context.draw_begin(is_erase_background=False)

        points_to_draw = min(chunk_size, total_points - drawn_count)

        for i in range(points_to_draw):
            point = point_cloud.get_point(drawn_count + i)
            render_context.draw_point(point)

        drawn_count += points_to_draw

        if drawn_count < total_points:
            render_context.schedule_timer_event(delay_ms=1, callback=draw_pass)

    draw_pass()
```

**Parameters:**
- Timer delay: 1 millisecond [S1, unofficial].
- Clear color: `{0.0f, 0.0f, 0.0f, 1.0f}` (black, opaque) when clearing is enabled [S1, unofficial].
- Depth clear value: `1.0f` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Order of Points**: Points are drawn in the order they appear in the data structure, not necessarily from front to back [S1, unofficial]. In the test case, points happened to be arranged from front to back, but this is coincidental [S1, unofficial].
- **Buffer Clearing**: If `isEraseBackground` is set to `true`, the previous frame's points are cleared, breaking the progressive effect [S1, unofficial].
- **Precision**: The source uses `float` for clear color and depth values, which is standard for D3D11 [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of points, but spread over multiple frames [S1, unofficial]. Each frame processes a fixed chunk of points [S1, unofficial].
- **Memory Complexity**: O(N) for storing the point cloud, plus O(1) for the rendering buffer [S1, unofficial].
- **Performance**: In a test scene with 10 planes of 1 million points each, the first frame shows very coarse rendering, the second frame becomes denser, and full rendering is achieved from the third frame onwards [S1, unofficial].
- **Strengths**: Allows immediate visual feedback for large datasets; reduces initial frame latency [S1, unofficial].
- **Limitations**: Requires multiple frames to reach full resolution; dependent on point ordering for visual quality (if points are not sorted by depth, the progressive effect may look uneven) [S1, unofficial].

## Background
This technique is described in a blog post by yumimatoba14, which details the implementation of a point cloud rendering feature in a custom engine using Direct3D 11 [S1, unofficial]. The post is part of a series on implementing point cloud display functions, including memory-mapped files and Level of Detail (LOD) data construction [S1, unofficial]. In the specific revision implementing progressive view mode, LOD is explicitly noted as unimplemented [S1, unofficial]. The implementation revision is 8587c78d1d323c2446bd09d38ce4193fab723565 [S1, unofficial].

## Sources
[S1] プログレッシブ表示とLODを実装してみる（点群表示機能を自作してみる その５）, https://qiita.com/yumimatoba14/items/f9e7684949c33a8dcf34, fetched 2026-10-27 (unofficial)
