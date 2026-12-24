# quant-fit · 本地大模型量化显存与吞吐估算台

[![CI](https://github.com/temptation2017/quant-fit/actions/workflows/ci.yml/badge.svg)](https://github.com/temptation2017/quant-fit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

在浏览器里估算一个本地大模型在不同量化档位下需要多少显存、KV 缓存占多少、能否放进消费级显卡或 Apple Silicon 统一内存，以及解码速度大概是多少。零依赖、纯前端，所有计算都在本地完成。

灵感来自近期关于「26B 推理模型压缩到约 4.8 GB」的讨论：权重量化（FP16 到 Q4_K_M、IQ2_XS、1.58-bit）、GQA 对 KV 缓存的压缩、MoE 的激活参数，共同决定一个模型能不能在本地跑起来，以及跑得多快。

**在线演示：<https://temptation2017.github.io/quant-fit/>**

## 本地运行

不需要安装依赖，任意静态服务器即可（ES module 不能用 `file://` 直接打开）：

```bash
git clone https://github.com/temptation2017/quant-fit.git
cd quant-fit
python3 -m http.server 8080
# 打开 http://localhost:8080
```

运行测试（Node 22+）：

```bash
node --test
```

## 核心功能

- **模型预设**：26B Reasoning (GQA)（默认）、7B / 14B / 32B / 70B Dense、8×7B MoE、120B MoE，也可手动改层数、hidden size、头数、KV 头数、总参数和激活参数。
- **硬件预设**：Mac Apple Silicon 16 / 36 / 64 / 128 GB（统一内存按约 75% 作为可用预算），RTX 4060 / 4070 / 4090 / 5090、H100 80GB，也可自定义可用显存和带宽。
- **量化档位**：FP16、Q8_0、FP8、Q6_K、Q5_K_M、Q4_K_M、Q3_K_M、IQ2_XS、1.58-bit，bpw 可连续调节。
- **KV 缓存精度**：fp16、q8_0、q4_0。
- **实时指标**：总占用、权重、KV 缓存、剩余显存、状态（可放入 / 接近上限 / 显存不足）、最大上下文、解码 tok/s 区间。
- **图表**：显存构成堆叠条、各量化档位横向堆叠对比图（带硬件上限虚线）、上下文长度（2K–256K，对数轴）与总占用的三条 KV 精度曲线。
- **交互**：点击图中的量化条或表格行即可切换量化；参数变化实时同步到 URL hash，刷新或分享链接都能还原场景。
- **导出**：复制 Markdown 摘要、复制分享链接、导出量化对比 SVG、重置默认。

## 估算公式与假设

记 `GiB = 1024³` 字节，带宽按厂商标称的 GB/s（10⁹ 字节/秒）。

| 项目 | 公式 |
| --- | --- |
| 权重 | `totalParamsB × 10⁹ × bpw / 8 / GiB` |
| KV 每 token | `2 × layers × numKvHeads × headDim × kvBytesPerElem`，其中 `headDim = hiddenSize / numHeads` |
| KV 缓存 | `KV每token × contextLength × concurrency / GiB` |
| 运行时开销 | `0.35 + min(8, 0.1 × concurrency × hiddenSize / 4096 × layers / 32)` GiB |
| 总占用 | 权重 + KV 缓存 + 运行时开销 |
| 占用率与状态 | `总占用 / 可用显存`；≤ 0.85 为可放入，0.85–1.0 为接近上限，> 1.0 为显存不足 |
| 最大上下文 | `(可用显存 − 权重 − 开销) × GiB / (KV每token × concurrency)` 向下取整；权重加开销已超出时为 0 |
| 解码读取量 | `activeParamsB × 10⁹ × bpw / 8 + KV每token × 当前上下文长度` |
| 解码上限 | `带宽 × 10⁹ / 解码读取量`，实际区间按上限的 65%–80% |

说明：

- bpw 取各量化格式常见的实际每权重位数（含 scale 等开销），例如 Q4_K_M 为 4.85、IQ2_XS 为 2.31、三值量化 1.58-bit 为 1.60。
- KV 的 q8_0 按每 32 个元素 34 字节（1.0625 B/元素），q4_0 按每 32 个元素 18 字节（0.5625 B/元素）。
- 解码是访存瓶颈：每生成一个 token 需要把激活参数的权重读一遍，并读取当前上下文长度下该序列的 KV 缓存。这里用**当前上下文长度**，相当于解码进行到该长度时的瞬时速度，偏保守。
- MoE 的显存按总参数计算，解码速度按激活参数计算。
- 并发大于 1 时，一步解码中权重只读一次、服务多个序列，页面另外给出聚合吞吐估算。
- 运行时开销是保守的经验值，覆盖推理框架常驻内存和激活缓冲，不随上下文变化。

## 典型场景

| 场景 | 权重量化 | 硬件 | 权重大小 | 结果 |
| --- | --- | --- | --- | --- |
| 26B Reasoning，8K 上下文 | 1.58-bit | Mac 16GB（可用 12 GiB） | 约 4.84 GiB | 可放入，总占用约 6.9 GiB |
| 26B Reasoning，8K 上下文 | IQ2_XS | Mac 16GB（可用 12 GiB） | 约 6.99 GiB | 可放入 |
| 26B Reasoning，8K 上下文 | Q4_K_M | Mac 36GB（可用 27 GiB） | 约 14.68 GiB | 可放入，解码约 10–13 tok/s |
| 26B Reasoning，8K 上下文 | FP16 | Mac 36GB（可用 27 GiB） | 约 48.43 GiB | 显存不足 |
| 70B Dense，Q4_K_M | Q4_K_M | RTX 4060 8GB | 约 39.9 GiB | 显存不足 |

（以上为默认 KV fp16、并发 1 时的估算值。）

## 项目结构

```
index.html          页面
styles.css          样式
src/presets.js      模型、硬件、量化、KV 精度预设
src/calc.js         估算、对比、曲线、URL hash、Markdown 报告（无 DOM 依赖）
src/charts.js       生成内联 SVG 图表
src/app.js          页面交互与 URL 同步
test/calc.test.mjs  node --test 测试
```

`src/calc.js` 和 `src/charts.js` 不依赖 DOM，可以在 Node 中直接 import 使用。

## 局限性与后续方向

- 只做理论估算，没有考虑具体框架的内存分配策略、显存碎片、CUDA/Metal 上下文占用、多卡切分等。
- 解码速度只按访存上限估算，没有建模计算瓶颈、prefill 阶段、投机解码、Flash Attention 等优化。
- MoE 假设每 token 激活固定数量的专家，没有考虑专家缓存和 offload。
- 预设是公开的通用结构参数，具体模型的实际文件大小可能因 embedding、输出层是否单独量化而略有差异。
- 后续可以加入：prefill 速度估算、CPU/GPU 混合 offload、多卡张量并行、更多量化格式和实测数据校准。

## 许可证

[MIT](LICENSE) © 2026 temptation2017
