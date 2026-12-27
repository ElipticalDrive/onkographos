# MA_3d 头部追踪 3D 高斯渲染

## 简介

基于 Three.js + MediaPipe Face Mesh 的 3D 高斯泼溅渲染项目，支持头部追踪透视窗口效果。通过摄像头实时捕获用户头部位置，结合离轴投影（Off-Axis Projection）算法，在屏幕上模拟出真实的视差与立体感，让 3D 场景如同透过一扇真实窗口般呈现在眼前。

## 技术栈

- **Three.js** — WebGL 3D 渲染引擎
- **MediaPipe Face Mesh** — 面部关键点检测，用于头部追踪
- **WebGL** — 底层图形渲染
- **Vite** — 前端构建与开发服务器
- **gsplat** — 3D 高斯泼溅（3D Gaussian Splatting）渲染库

## 目录结构

```
MA_3d/
├── src/
│   ├── gaussian-loader.js   # 高斯模型加载
│   ├── gaussian-viewer.js   # 高斯渲染视图管理
│   ├── scene.js             # 场景、相机、渲染器与场景对象
│   ├── tracker.js           # MediaPipe 头部追踪封装
│   ├── projection.js        # 离轴投影与景深模式计算
│   ├── ui.js                # UI 参数与控件绑定
│   ├── loader.js            # 通用 3D 模型加载
│   ├── main.js              # 应用入口与主循环
│   └── style.css            # 页面样式
├── public/
│   └── mediapipe/           # MediaPipe Face Mesh 的 wasm/bin 资源
├── mesh.ply                 # 3D 高斯模型数据
├── index.html               # 入口 HTML
├── vite.config.js           # Vite 配置
└── package.json
```

## 快速开始

```bash
# 安装依赖
npm install

# 启动开发服务器（默认端口 5173）
npm run dev

# 构建生产版本
npm run build

# 预览构建产物
npm run preview
```

启动后在浏览器中打开 `http://localhost:5173`，授权摄像头权限即可体验头部追踪效果。

## 注意事项

- 需要支持 WebGL 的现代浏览器（推荐 Chrome / Edge 最新版本）。
- 运行时需要授权摄像头权限，用于 MediaPipe 实时面部检测。
- `mesh.ply` 为 3D 高斯模型数据文件，请保留在项目根目录。
- 项目依赖 `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` 头部以启用多线程能力，Vite 配置中已设置。
- 支持的导入模型格式：`.glb` `.gltf` `.obj` `.fbx` `.stl` `.ply` `.splat` `.ksplat` `.spz`。

## 快捷键

| 快捷键 | 功能 |
|--------|------|
| `H` | 切换头部追踪 |
| `1`–`4` | 切换景深模式（标准 / 景深 / 立体 / 红蓝） |
| `F` | 全屏 |
| `O` | 导入 3D 模型 |
| `R` | 重置视角 |
| `I` | 切换设置面板 |
| `M` | 沉浸模式 |
| `T` | 切换场景 |

## 参考文档

- [头部追踪透视窗口：从零构建的可行性开发文档.md](./头部追踪透视窗口：从零构建的可行性开发文档.md)

## License

MIT
