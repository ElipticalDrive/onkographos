**English** | [中文](#chinese)

<a id="top"></a>

# WebGPU Sorting

A TypeScript reference project and demo for sorting `Uint32Array` data with WebGPU compute shaders. It contains Bitonic Sort and Radix Sort implementations written in WGSL, plus benchmarks and browser tests.

[Documentation](https://holtwood-projects.github.io/webgpu-sorting/) · [Live demo](https://holtwood-projects.github.io/webgpu-sorting/playground/)

## Try it

The package is not currently published to the npm registry, but the v1.0.3 npm tarball is attached to the GitHub Release:

```bash
npm install https://github.com/holtwood-projects/webgpu-sorting/releases/download/v1.0.3/webgpu-sorting-1.0.3.tgz
```

To test a local checkout instead, run `npm pack` in the repository and install the generated tarball in your application.

The core API looks like this:

```ts
const context = new GPUContext();
await context.initialize();

const sorter = new BitonicSorter(context);
const input = new Uint32Array([5, 2, 8, 1, 9, 3]);
const result = await sorter.sort(input);

console.log(result.sortedData);

sorter.destroy();
context.destroy();
```

Which sorter should you use?

- `BitonicSorter`: clear sorting-network implementation, suitable for demos and medium-sized arrays.
- `RadixSorter`: better fit for large fixed-width integer arrays.
- Native `Array.sort()`: often simpler and faster for small arrays because GPU setup and copies have real overhead.

The scan implementation uses a tiled Blelloch scan with regression coverage for non-power-of-two input sizes.

## Browser support

Chrome and Edge 113+ are the recommended targets. Firefox support is experimental and currently expects Nightly with `dom.webgpu.enabled`; Safari 18+ has partial support on newer macOS versions.

The local demo server sets COOP/COEP headers in `vite.config.ts`; the hosted demo is static and does not depend on a backend.

## Develop

Requires Node.js 20 or newer.

```bash
npm install
npm run dev
```

Common checks:

```bash
npm run lint
npm run typecheck
npm run test
npm run build
```

Other useful commands:

```bash
npm run build:demo     # build the interactive demo
npm run build:site     # build the documentation site
npm run test:coverage  # unit tests with coverage
npm run test:browser   # Playwright browser tests
```

## Repository layout

```text
src/       library and demo source
docs/      VitePress documentation
test/      Vitest unit tests and Playwright browser tests
index.html demo entry
```

## License

[MIT](LICENSE)

---

<a id="chinese"></a>
[English](#top) | **中文**

# WebGPU Sorting

一个用 WebGPU 计算着色器排序 `Uint32Array` 的 TypeScript 参考实现和 Demo。仓库包含 Bitonic Sort 与 Radix Sort 两套 WGSL 实现，以及基准测试和浏览器测试。

[文档](https://holtwood-projects.github.io/webgpu-sorting/) · [在线 Demo](https://holtwood-projects.github.io/webgpu-sorting/playground/)

## 试用

这个包目前没有发布到 npm registry，但 v1.0.3 的 npm tarball 已经附在 GitHub Release 里：

```bash
npm install https://github.com/holtwood-projects/webgpu-sorting/releases/download/v1.0.3/webgpu-sorting-1.0.3.tgz
```

如果要测试本地源码副本，可以在仓库里运行 `npm pack`，再在应用中安装生成的 tarball。

核心 API 大致这样使用：

```ts
const context = new GPUContext();
await context.initialize();

const sorter = new BitonicSorter(context);
const input = new Uint32Array([5, 2, 8, 1, 9, 3]);
const result = await sorter.sort(input);

console.log(result.sortedData);

sorter.destroy();
context.destroy();
```

怎么选算法：

- `BitonicSorter`：排序网络结构清楚，适合演示和中等规模数组。
- `RadixSorter`：更适合大规模定宽整数数组。
- 原生 `Array.sort()`：小数组通常更简单也更快，因为 GPU 初始化和数据拷贝都有固定开销。

项目里的前缀扫描使用分块 Blelloch scan，并有针对非 2 的幂输入长度的回归测试。

## 浏览器支持

推荐 Chrome / Edge 113+。Firefox 目前是实验支持，通常需要 Nightly 并打开 `dom.webgpu.enabled`；Safari 18+ 在较新的 macOS 上有部分支持。

本地 Demo 服务器在 `vite.config.ts` 里配置了 COOP/COEP 响应头；线上 Demo 是纯静态页面，不依赖后端服务。

## 开发

需要 Node.js 20 或更高版本。

```bash
npm install
npm run dev
```

常用检查：

```bash
npm run lint
npm run typecheck
npm run test
npm run build
```

其他命令：

```bash
npm run build:demo     # 构建交互 Demo
npm run build:site     # 构建文档站
npm run test:coverage  # 单元测试和覆盖率
npm run test:browser   # Playwright 浏览器测试
```

## 仓库结构

```text
src/       库和 Demo 源码
docs/      VitePress 文档
test/      Vitest 单元测试与 Playwright 浏览器测试
index.html Demo 入口
```

## 许可证

[MIT](LICENSE)
