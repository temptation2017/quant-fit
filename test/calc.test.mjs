import { test } from "node:test";
import assert from "node:assert/strict";
import {
  MODEL_PRESETS,
  HARDWARE_PRESETS,
  QUANT_PRESETS,
  KV_PRECISIONS,
  DEFAULT_CONFIG,
  CONTEXT_POINTS,
} from "../src/presets.js";
import {
  normalizeConfig,
  applyModelPreset,
  applyHardwarePreset,
  estimateMemory,
  compareQuantizations,
  buildContextCurve,
  encodeStateToHash,
  decodeStateFromHash,
  formatMarkdownReport,
  kvBytesPerToken,
} from "../src/calc.js";
import { renderQuantChartSvg, renderContextCurveSvg } from "../src/charts.js";

const GIB = 1024 ** 3;
const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) <= eps, `${a} ≈ ${b}`);
const model = (id) => MODEL_PRESETS.find((m) => m.id === id);

test("预设数据完整", () => {
  assert.equal(MODEL_PRESETS.length, 7);
  assert.equal(QUANT_PRESETS.length, 9);
  assert.equal(KV_PRECISIONS.length, 3);
  assert.equal(HARDWARE_PRESETS.filter((h) => h.group === "Mac").length, 4);
  const m = model("reasoning-26b");
  assert.deepEqual([m.totalParamsB, m.layers, m.hiddenSize, m.numHeads, m.numKvHeads], [26, 48, 5120, 40, 8]);
  assert.equal(DEFAULT_CONFIG.modelId, "reasoning-26b");
  const mac16 = HARDWARE_PRESETS.find((h) => h.id === "mac-16");
  assert.equal(mac16.usableGiB, 12);
});

test("权重显存按 totalParams × bpw / 8 计算", () => {
  const r = estimateMemory(DEFAULT_CONFIG);
  close(r.weightsGiB, (26e9 * 4.85) / 8 / GIB);
  close(r.weightsGiB, 14.68, 0.01);
});

test("26B 在 1.58-bit 与 IQ2_XS 下权重约 5–7 GiB", () => {
  const m158 = compareQuantizations(DEFAULT_CONFIG).find((q) => q.quantId === "bit158");
  const miq = compareQuantizations(DEFAULT_CONFIG).find((q) => q.quantId === "iq2_xs");
  assert.ok(m158.weightsGiB >= 4.5 && m158.weightsGiB <= 5.5, String(m158.weightsGiB));
  assert.ok(miq.weightsGiB >= 6.5 && miq.weightsGiB <= 7.5, String(miq.weightsGiB));
  close(m158.weightsGiB, 4.843, 0.01);
});

test("GQA KV 缓存每 token 字节数", () => {
  const cfg = normalizeConfig(DEFAULT_CONFIG);
  // 2 × 48 层 × 8 KV 头 × 128 headDim × 2 字节
  assert.equal(kvBytesPerToken(cfg), 196608);
  const r = estimateMemory(cfg);
  close(r.kvCacheGiB, (196608 * 8192) / GIB);
  close(r.kvCacheGiB, 1.5);
});

test("KV 缓存随上下文和并发线性增长，KV 量化按比例缩小", () => {
  const a = estimateMemory({ ...DEFAULT_CONFIG, contextLength: 4096 });
  const b = estimateMemory({ ...DEFAULT_CONFIG, contextLength: 8192 });
  const c = estimateMemory({ ...DEFAULT_CONFIG, contextLength: 8192, concurrency: 4 });
  close(b.kvCacheGiB, a.kvCacheGiB * 2);
  close(c.kvCacheGiB, b.kvCacheGiB * 4);
  const q8 = estimateMemory({ ...DEFAULT_CONFIG, kvBytesPerElem: 1.0625 });
  const q4 = estimateMemory({ ...DEFAULT_CONFIG, kvBytesPerElem: 0.5625 });
  close(q8.kvCacheGiB / b.kvCacheGiB, 1.0625 / 2);
  close(q4.kvCacheGiB / b.kvCacheGiB, 0.5625 / 2);
});

test("GQA 相比 MHA 显著减少 KV 缓存", () => {
  const gqa = estimateMemory(DEFAULT_CONFIG);
  const mha = estimateMemory({ ...DEFAULT_CONFIG, numKvHeads: 40 });
  close(mha.kvCacheGiB / gqa.kvCacheGiB, 5);
});

test("MoE 显存按总参数，解码速度按激活参数", () => {
  const moe = applyModelPreset({ ...DEFAULT_CONFIG, quantId: "q4_k_m", bpw: 4.85 }, "moe-8x7b");
  const r = estimateMemory(moe);
  close(r.weightsGiB, (46.7e9 * 4.85) / 8 / GIB);
  assert.equal(r.activeWeightBytes, 12.9e9 * (4.85 / 8));
  // 同样激活参数的稠密模型，解码上限接近；总参数更大只影响显存
  const denseLike = estimateMemory({ ...moe, totalParamsB: 12.9 });
  assert.ok(denseLike.weightsGiB < r.weightsGiB);
  close(denseLike.decodeCeilingTokPerSec, r.decodeCeilingTokPerSec);
  const allActive = estimateMemory({ ...moe, activeParamsB: 46.7 });
  assert.ok(allActive.decodeCeilingTokPerSec < r.decodeCeilingTokPerSec / 3);
});

test("解码速度：带宽上限与 65%–80% 区间", () => {
  const r = estimateMemory(DEFAULT_CONFIG);
  const bytes = 26e9 * (4.85 / 8) + 196608 * 8192;
  close(r.bytesPerToken, bytes, 1e-3);
  close(r.decodeCeilingTokPerSec, 273e9 / bytes, 1e-9);
  close(r.decodeTokPerSec.low, r.decodeCeilingTokPerSec * 0.65);
  close(r.decodeTokPerSec.high, r.decodeCeilingTokPerSec * 0.8);
  const fast = estimateMemory(applyHardwarePreset(DEFAULT_CONFIG, "rtx-4090"));
  assert.ok(fast.decodeCeilingTokPerSec > r.decodeCeilingTokPerSec);
});

test("并发时聚合吞吐高于单路，但每路速度下降", () => {
  const one = estimateMemory(DEFAULT_CONFIG);
  const four = estimateMemory({ ...DEFAULT_CONFIG, concurrency: 4 });
  assert.ok(four.batchTokPerSec.low > one.batchTokPerSec.low);
  assert.ok(four.batchTokPerSec.low < one.batchTokPerSec.low * 4);
});

test("状态分级：fit / tight / oom", () => {
  const fit = estimateMemory(DEFAULT_CONFIG);
  assert.equal(fit.status, "fit");
  const base = fit.weightsGiB + fit.kvCacheGiB + fit.overheadGiB;
  const tight = estimateMemory({ ...DEFAULT_CONFIG, usableVramGiB: base / 0.9 });
  assert.equal(tight.status, "tight");
  const edge = estimateMemory({ ...DEFAULT_CONFIG, usableVramGiB: (base / 0.85) * 1.000001 });
  assert.equal(edge.status, "fit");
  const oom = estimateMemory({ ...DEFAULT_CONFIG, usableVramGiB: base / 1.01 });
  assert.equal(oom.status, "oom");
  const small = estimateMemory(applyHardwarePreset({ ...DEFAULT_CONFIG, quantId: "fp16", bpw: 16 }, "rtx-4060"));
  assert.equal(small.status, "oom");
});

test("maxContext 边界：恰好放下，再多一个 token 超出", () => {
  const r = estimateMemory(DEFAULT_CONFIG);
  const at = estimateMemory({ ...DEFAULT_CONFIG, contextLength: r.maxContext });
  assert.ok(at.totalGiB <= at.usableVramGiB + 1e-9);
  const over = estimateMemory({ ...DEFAULT_CONFIG, contextLength: r.maxContext + 1 });
  assert.ok(over.totalGiB > over.usableVramGiB);
  assert.equal(r.maxContext, 64348);
});

test("权重加开销已超显存时 maxContext 为 0", () => {
  const r = estimateMemory(applyHardwarePreset(applyModelPreset(DEFAULT_CONFIG, "dense-70b"), "rtx-4060"));
  assert.equal(r.maxContext, 0);
  assert.equal(r.status, "oom");
});

test("量化对比矩阵覆盖全部档位且权重量递减", () => {
  const m = compareQuantizations(DEFAULT_CONFIG);
  assert.equal(m.length, QUANT_PRESETS.length);
  for (let i = 1; i < m.length; i++) assert.ok(m[i].weightsGiB < m[i - 1].weightsGiB);
  assert.equal(m.filter((q) => q.active).length, 1);
  assert.equal(m.find((q) => q.active).quantId, "q4_k_m");
});

test("上下文曲线单调递增，Q4 KV 始终低于 FP16 KV", () => {
  const c = buildContextCurve(DEFAULT_CONFIG);
  assert.deepEqual(c.contextPoints, CONTEXT_POINTS);
  assert.equal(c.series.length, 3);
  for (const s of c.series) {
    for (let i = 1; i < s.points.length; i++) assert.ok(s.points[i].totalGiB > s.points[i - 1].totalGiB);
  }
  const [fp16, q8, q4] = c.series;
  fp16.points.forEach((p, i) => {
    assert.ok(q8.points[i].totalGiB < p.totalGiB);
    assert.ok(q4.points[i].totalGiB < q8.points[i].totalGiB);
  });
});

test("hash 往返保持场景", () => {
  const cfg = normalizeConfig({ ...DEFAULT_CONFIG, contextLength: 32768, concurrency: 3, kvId: "q8_0", kvBytesPerElem: 1.0625 });
  const hash = encodeStateToHash(cfg);
  assert.ok(hash.startsWith("#m=reasoning-26b"));
  assert.deepEqual(decodeStateFromHash(hash), cfg);
  assert.deepEqual(decodeStateFromHash(hash.slice(1)), cfg);
});

test("无效 hash 回退默认值并做范围限制", () => {
  assert.deepEqual(decodeStateFromHash(""), { ...DEFAULT_CONFIG });
  assert.deepEqual(decodeStateFromHash("#"), { ...DEFAULT_CONFIG });
  assert.deepEqual(decodeStateFromHash("#garbage&x=1"), { ...DEFAULT_CONFIG });
  const bad = decodeStateFromHash("#m=<script>&ctx=abc&n=-5&bpw=999&l=1e999&tp=NaN");
  assert.equal(bad.contextLength, DEFAULT_CONFIG.contextLength);
  assert.equal(bad.concurrency, 1);
  assert.equal(bad.bpw, 32);
  assert.equal(bad.layers, DEFAULT_CONFIG.layers);
  assert.equal(bad.modelId, "reasoning-26b");
  const onlyModel = decodeStateFromHash("#m=dense-70b");
  assert.equal(onlyModel.totalParamsB, 70.6);
  assert.equal(onlyModel.layers, 80);
});

test("normalizeConfig 约束激活参数与 KV 头数", () => {
  const c = normalizeConfig({ ...DEFAULT_CONFIG, activeParamsB: 100, numKvHeads: 99 });
  assert.equal(c.activeParamsB, 26);
  assert.equal(c.numKvHeads, 40);
});

test("Markdown 报告包含关键字段与对比表", () => {
  const r = estimateMemory(DEFAULT_CONFIG);
  const md = formatMarkdownReport(DEFAULT_CONFIG, r, compareQuantizations(DEFAULT_CONFIG));
  assert.match(md, /26B Reasoning/);
  assert.match(md, /\| 权重量化|\| 权重 \| 14\.68 GiB \|/);
  assert.match(md, /最大上下文 \| 64,348/);
  assert.match(md, /Q4_K_M ◀/);
  assert.match(md, /可放入/);
  assert.equal(md.split("\n").filter((l) => l.startsWith("| ")).length >= 12, true);
});

test("量化对比 SVG 含全部档位、可选中属性和上限线", () => {
  const m = compareQuantizations(DEFAULT_CONFIG);
  const svg = renderQuantChartSvg(m, 27, "q4_k_m");
  assert.match(svg, /^<svg /);
  assert.match(svg, /<\/svg>$/);
  for (const q of QUANT_PRESETS) assert.ok(svg.includes('data-quant-id="' + q.id + '"'), q.id);
  assert.match(svg, /class="quant-bar active" data-quant-id="q4_k_m"/);
  assert.match(svg, /class="ceiling"/);
  assert.match(svg, /tok\/s/);
  assert.ok(!/NaN|Infinity|undefined/.test(svg));
});

test("上下文曲线 SVG 含三条曲线与当前上下文标记", () => {
  const c = buildContextCurve(DEFAULT_CONFIG);
  const svg = renderContextCurveSvg(c, 27, 8192);
  assert.equal((svg.match(/<path class="curve/g) || []).length, 3);
  assert.match(svg, /class="current-context"/);
  assert.match(svg, /class="ceiling"/);
  assert.match(svg, /256K/);
  assert.ok(!/NaN|Infinity|undefined/.test(svg));
});

test("SVG 对极端输入不产生非法数值", () => {
  const cfg = normalizeConfig({ ...DEFAULT_CONFIG, contextLength: 1, usableVramGiB: 0.5, concurrency: 256, totalParamsB: 2000 });
  const svg1 = renderQuantChartSvg(compareQuantizations(cfg), cfg.usableVramGiB, cfg.quantId);
  const svg2 = renderContextCurveSvg(buildContextCurve(cfg), cfg.usableVramGiB, cfg.contextLength);
  assert.ok(!/NaN|Infinity|undefined/.test(svg1 + svg2));
});
