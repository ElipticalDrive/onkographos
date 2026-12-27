# FieldLab

> **项目定位**：SimScope 的纯 C++ 点云处理与验证核心，可独立构建、运行、测试和 Benchmark。
> **README 作用**：提供项目入口、范围摘要和权威文档导航；详细需求与任务以 `specs/` 为准。

FieldLab 是一个面向工业三维数据的 C++ 点云处理核心与验证工具。

它负责将点云数据从“可读取的文件”变成“可验证、可复现、可被 SimScope 消费的处理结果”。

> 当前状态：项目规划中，尚未开始编码。

## 第一阶段目标

完成一条可从命令行执行的点云处理流程：

```text
导入点云
  -> 降采样 / 滤波
  -> 刚体变换或配准
  -> 偏差计算
  -> 正确性与性能证据
  -> SimScope 版本化结果包
```

第一版重点不是实现完整的工业检测产品，而是建立可靠的 C++ 工程、算法验证和性能评测能力。

## 计划能力

- 导入 PLY 或简单文本格式的点云。
- 体素降采样和基础去噪。
- 已知刚体变换数据生成与验证。
- 可解释的基础点到点 ICP；PCL 仅作为后期可选对照。
- 点到点或点到参考表面的偏差计算。
- 记录点数、类型明确的参数、耗时、可用时的内存、迭代次数和误差指标。
- 通过 JSON/CSV 等结构化格式导出结果，供 SimScope 显示偏差云图和统计信息。

## 边界

FieldLab 专注于算法和数据处理，不负责三维交互界面。

- 三维渲染、拾取、云图和公差分析由 SimScope 负责。
- Qt 不进入核心算法模块；第一版以 CLI 为主。
- 不在第一阶段实现通用插件系统、完整 CAD/CAE、手机扫描或自研 SLAM。
- Worker 进程与 IPC 不属于当前项目目标；未来只有出现明确的任务隔离需求时才考虑。
- FieldLab v1 不维护正式状态机；未来异步任务状态由 SimScope 应用层负责。

## 技术方向

- C++20
- CMake
- 自动化测试
- Eigen：向量、矩阵和刚体变换
- PCL：后期用于算法对照，不替代基础实现

## 计划目录

```text
FieldLab/
├─ src/
│  ├─ core/         # PointCloud、结果模型和通用数据结构
│  ├─ io/           # 点云导入与结果导出
│  ├─ algorithms/   # 降采样、滤波、配准和偏差计算
│  ├─ workflow/     # 固定的预处理→配准→偏差流程
│  ├─ result_io/    # FieldLab—SimScope 结果包
│  └─ cli/          # 命令行工作流
├─ tests/
├─ benchmarks/
├─ examples/
└─ docs/
```

## 验收标准

第一版完成时，应能对一份公开点云执行完整流程，并回答：

1. 输入数据是什么、参数是什么？
2. 算法结果是否通过已知变换或已知距离测试？
3. 各处理步骤的误差、耗时和内存结论是否有可复现测量依据？
4. SimScope 如何读取并展示这些结果？

## 后续关系

```text
FieldLab：计算、验证、结果导出
             ↓
统一结果：PointCloud / Transform / Deviation / Metrics
             ↓
SimScope：三维查看、偏差云图、公差分析
```

## 文档导航

- [文档总索引](docs/README.md)
- [FieldLab 正式需求](specs/001-fieldlab-point-cloud-core/spec.md)
- [产品定位与功能评审](specs/001-fieldlab-point-cloud-core/product-positioning.md)
- [详细功能说明](specs/001-fieldlab-point-cloud-core/functional-specification.md)
- [系统设计](specs/001-fieldlab-point-cloud-core/plan.md)
- [可执行任务](specs/001-fieldlab-point-cloud-core/tasks.md)
- [项目宪章](.specify/memory/constitution.md)
