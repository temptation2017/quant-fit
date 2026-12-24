import {
  MODEL_PRESETS,
  HARDWARE_PRESETS,
  QUANT_PRESETS,
  KV_PRECISIONS,
  CONTEXT_POINTS,
  DEFAULT_CONFIG,
  findById,
} from "./presets.js";

const GIB = 1024 ** 3;
const BASE_RUNTIME_GIB = 0.35;
// 实测解码带宽利用率通常在理论上限的 65%–80%
export const EFFICIENCY_LOW = 0.65;
export const EFFICIENCY_HIGH = 0.8;
export const FIT_THRESHOLD = 0.85;

export const LIMITS = {
  totalParamsB: [0.1, 2000],
  activeParamsB: [0.05, 2000],
  layers: [1, 512],
  hiddenSize: [64, 65536],
  numHeads: [1, 512],
  numKvHeads: [1, 512],
  bpw: [0.5, 32],
  kvBytesPerElem: [0.25, 4],
  usableVramGiB: [0.5, 4096],
  bandwidthGBs: [1, 20000],
  contextLength: [128, 1048576],
  concurrency: [1, 256],
};

const INT_FIELDS = new Set(["layers", "hiddenSize", "numHeads", "numKvHeads", "contextLength", "concurrency"]);

function clampNum(value, [min, max], fallback, integer) {
  let n = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(n)) n = fallback;
  n = Math.min(max, Math.max(min, n));
  return integer ? Math.round(n) : n;
}

export function normalizeConfig(input = {}) {
  const cfg = { ...DEFAULT_CONFIG };
  for (const key of Object.keys(LIMITS)) {
    if (input[key] !== undefined && input[key] !== null && input[key] !== "") {
      cfg[key] = clampNum(input[key], LIMITS[key], DEFAULT_CONFIG[key], INT_FIELDS.has(key));
    }
  }
  cfg.modelId = findById(MODEL_PRESETS, input.modelId) || input.modelId === "custom" ? input.modelId : guessModelId(cfg);
  cfg.hardwareId = findById(HARDWARE_PRESETS, input.hardwareId) ? input.hardwareId : "custom";
  cfg.quantId = findById(QUANT_PRESETS, input.quantId) ? input.quantId : "custom";
  cfg.kvId = findById(KV_PRECISIONS, input.kvId) ? input.kvId : "custom";
  if (cfg.activeParamsB > cfg.totalParamsB) cfg.activeParamsB = cfg.totalParamsB;
  if (cfg.numKvHeads > cfg.numHeads) cfg.numKvHeads = cfg.numHeads;
  return cfg;
}

function guessModelId(cfg) {
  const m = MODEL_PRESETS.find(
    (p) =>
      p.totalParamsB === cfg.totalParamsB &&
      p.layers === cfg.layers &&
      p.hiddenSize === cfg.hiddenSize &&
      p.numHeads === cfg.numHeads &&
      p.numKvHeads === cfg.numKvHeads,
  );
  return m ? m.id : "custom";
}

export function applyModelPreset(config, modelId) {
  const m = findById(MODEL_PRESETS, modelId);
  if (!m) return normalizeConfig(config);
  return normalizeConfig({
    ...config,
    modelId,
    totalParamsB: m.totalParamsB,
    activeParamsB: m.activeParamsB,
    layers: m.layers,
    hiddenSize: m.hiddenSize,
    numHeads: m.numHeads,
    numKvHeads: m.numKvHeads,
  });
}

export function applyHardwarePreset(config, hardwareId) {
  const h = findById(HARDWARE_PRESETS, hardwareId);
  if (!h || hardwareId === "custom") return normalizeConfig({ ...config, hardwareId: "custom" });
  return normalizeConfig({ ...config, hardwareId, usableVramGiB: h.usableGiB, bandwidthGBs: h.bandwidthGBs });
}

export function applyQuantPreset(config, quantId) {
  const q = findById(QUANT_PRESETS, quantId);
  if (!q) return normalizeConfig(config);
  return normalizeConfig({ ...config, quantId, bpw: q.bpw });
}

export function applyKvPreset(config, kvId) {
  const k = findById(KV_PRECISIONS, kvId);
  if (!k) return normalizeConfig(config);
  return normalizeConfig({ ...config, kvId, kvBytesPerElem: k.bytesPerElem });
}

export function headDim(cfg) {
  return cfg.hiddenSize / cfg.numHeads;
}

// 每个 token 的 KV 字节数：K、V 两份 × 层数 × KV 头数 × headDim × 每元素字节
export function kvBytesPerToken(cfg) {
  return 2 * cfg.layers * cfg.numKvHeads * headDim(cfg) * cfg.kvBytesPerElem;
}

// 运行时开销：基础 0.35 GiB + 与 hidden、层数、并发成正比的激活缓冲，上限 8 GiB
export function overheadGiB(cfg) {
  const activation = 0.1 * cfg.concurrency * (cfg.hiddenSize / 4096) * (cfg.layers / 32);
  return BASE_RUNTIME_GIB + Math.min(8, Math.max(0, activation));
}

export function classify(ratio) {
  if (!Number.isFinite(ratio) || ratio > 1) return "oom";
  if (ratio > FIT_THRESHOLD) return "tight";
  return "fit";
}

export function estimateMemory(config) {
  const cfg = normalizeConfig(config);
  const weightsGiB = (cfg.totalParamsB * 1e9 * (cfg.bpw / 8)) / GIB;
  const kvPerToken = kvBytesPerToken(cfg);
  const kvCacheGiB = (kvPerToken * cfg.contextLength * cfg.concurrency) / GIB;
  const overhead = overheadGiB(cfg);
  const totalGiB = weightsGiB + kvCacheGiB + overhead;
  const utilization = totalGiB / cfg.usableVramGiB;
  const status = classify(utilization);

  const kvBudgetBytes = (cfg.usableVramGiB - weightsGiB - overhead) * GIB;
  let maxContext = 0;
  if (kvBudgetBytes > 0) {
    maxContext = Math.floor(kvBudgetBytes / (kvPerToken * cfg.concurrency));
    maxContext = Math.min(maxContext, LIMITS.contextLength[1]);
  }

  // 解码时每个 token 读取全部激活权重，以及当前上下文长度下该序列的 KV
  const activeWeightBytes = cfg.activeParamsB * 1e9 * (cfg.bpw / 8);
  const kvReadBytes = kvPerToken * cfg.contextLength;
  const bytesPerToken = activeWeightBytes + kvReadBytes;
  const ceilingTokPerSec = (cfg.bandwidthGBs * 1e9) / bytesPerToken;
  // 并发时权重一次读取可服务多个序列，聚合吞吐按此估算
  const batchBytes = activeWeightBytes + kvReadBytes * cfg.concurrency;
  const batchCeiling = ((cfg.bandwidthGBs * 1e9) / batchBytes) * cfg.concurrency;

  return {
    config: cfg,
    headDim: headDim(cfg),
    weightsGiB,
    kvBytesPerToken: kvPerToken,
    kvCacheGiB,
    overheadGiB: overhead,
    totalGiB,
    usableVramGiB: cfg.usableVramGiB,
    freeGiB: cfg.usableVramGiB - totalGiB,
    utilization,
    status,
    maxContext,
    activeWeightBytes,
    kvReadBytes,
    bytesPerToken,
    decodeCeilingTokPerSec: ceilingTokPerSec,
    decodeTokPerSec: { low: ceilingTokPerSec * EFFICIENCY_LOW, high: ceilingTokPerSec * EFFICIENCY_HIGH },
    batchTokPerSec: { low: batchCeiling * EFFICIENCY_LOW, high: batchCeiling * EFFICIENCY_HIGH },
  };
}

export function compareQuantizations(config, quantList = QUANT_PRESETS) {
  const cfg = normalizeConfig(config);
  return quantList.map((q) => {
    const r = estimateMemory({ ...cfg, quantId: q.id, bpw: q.bpw });
    return {
      quantId: q.id,
      label: q.label,
      bpw: q.bpw,
      weightsGiB: r.weightsGiB,
      kvCacheGiB: r.kvCacheGiB,
      overheadGiB: r.overheadGiB,
      totalGiB: r.totalGiB,
      utilization: r.utilization,
      status: r.status,
      maxContext: r.maxContext,
      decodeCeilingTokPerSec: r.decodeCeilingTokPerSec,
      decodeTokPerSec: r.decodeTokPerSec,
      active: q.id === cfg.quantId,
    };
  });
}

export function buildContextCurve(config, contextPoints = CONTEXT_POINTS) {
  const cfg = normalizeConfig(config);
  const weightsGiB = (cfg.totalParamsB * 1e9 * (cfg.bpw / 8)) / GIB;
  const overhead = overheadGiB(cfg);
  const series = KV_PRECISIONS.map((k) => {
    const perToken = kvBytesPerToken({ ...cfg, kvBytesPerElem: k.bytesPerElem });
    return {
      kvId: k.id,
      label: k.label,
      points: contextPoints.map((ctx) => {
        const kvGiB = (perToken * ctx * cfg.concurrency) / GIB;
        const totalGiB = weightsGiB + kvGiB + overhead;
        return { context: ctx, kvGiB, totalGiB, status: classify(totalGiB / cfg.usableVramGiB) };
      }),
    };
  });
  return { contextPoints: [...contextPoints], weightsGiB, overheadGiB: overhead, usableVramGiB: cfg.usableVramGiB, currentContext: cfg.contextLength, series };
}

// URL hash：紧凑键名，便于分享
const HASH_KEYS = {
  m: "modelId",
  hw: "hardwareId",
  q: "quantId",
  k: "kvId",
  tp: "totalParamsB",
  ap: "activeParamsB",
  l: "layers",
  hs: "hiddenSize",
  nh: "numHeads",
  nkv: "numKvHeads",
  bpw: "bpw",
  kvb: "kvBytesPerElem",
  vram: "usableVramGiB",
  bw: "bandwidthGBs",
  ctx: "contextLength",
  n: "concurrency",
};
const ID_FIELDS = new Set(["modelId", "hardwareId", "quantId", "kvId"]);

function fmtNum(n) {
  return String(Math.round(n * 10000) / 10000);
}

export function encodeStateToHash(config) {
  const cfg = normalizeConfig(config);
  const parts = [];
  for (const [short, key] of Object.entries(HASH_KEYS)) {
    const v = cfg[key];
    parts.push(short + "=" + (ID_FIELDS.has(key) ? encodeURIComponent(v) : fmtNum(v)));
  }
  return "#" + parts.join("&");
}

export function decodeStateFromHash(hash) {
  const raw = String(hash || "").replace(/^#/, "");
  if (!raw) return { ...DEFAULT_CONFIG };
  const input = {};
  const reverse = HASH_KEYS;
  for (const pair of raw.split("&")) {
    if (!pair) continue;
    const eq = pair.indexOf("=");
    if (eq <= 0) continue;
    const k = pair.slice(0, eq);
    const key = reverse[k];
    if (!key) continue;
    let v;
    try {
      v = decodeURIComponent(pair.slice(eq + 1));
    } catch {
      continue;
    }
    if (ID_FIELDS.has(key)) {
      if (/^[a-z0-9_-]{1,32}$/i.test(v)) input[key] = v;
    } else if (/^-?\d*(\.\d+)?(e[+-]?\d+)?$/i.test(v.trim()) && v.trim() !== "") {
      input[key] = Number(v);
    }
  }
  // 只给了预设 id 而没给数值时，用预设值补齐
  const base = { ...DEFAULT_CONFIG };
  if (input.modelId && findById(MODEL_PRESETS, input.modelId)) {
    const m = findById(MODEL_PRESETS, input.modelId);
    Object.assign(base, { totalParamsB: m.totalParamsB, activeParamsB: m.activeParamsB, layers: m.layers, hiddenSize: m.hiddenSize, numHeads: m.numHeads, numKvHeads: m.numKvHeads });
  }
  if (input.hardwareId && findById(HARDWARE_PRESETS, input.hardwareId) && input.hardwareId !== "custom") {
    const h = findById(HARDWARE_PRESETS, input.hardwareId);
    Object.assign(base, { usableVramGiB: h.usableGiB, bandwidthGBs: h.bandwidthGBs });
  }
  if (input.quantId && findById(QUANT_PRESETS, input.quantId)) base.bpw = findById(QUANT_PRESETS, input.quantId).bpw;
  if (input.kvId && findById(KV_PRECISIONS, input.kvId)) base.kvBytesPerElem = findById(KV_PRECISIONS, input.kvId).bytesPerElem;
  return normalizeConfig({ ...base, ...input });
}

export const STATUS_TEXT = { fit: "可放入", tight: "接近上限", oom: "显存不足" };

export function fmtGiB(n) {
  return Number.isFinite(n) ? n.toFixed(2) : "-";
}

export function fmtInt(n) {
  return Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "-";
}

function modelLabel(cfg) {
  const m = findById(MODEL_PRESETS, cfg.modelId);
  return m ? m.label : "自定义模型";
}

function hardwareLabel(cfg) {
  const h = findById(HARDWARE_PRESETS, cfg.hardwareId);
  return h && h.id !== "custom" ? h.label : "自定义硬件";
}

function quantLabel(cfg) {
  const q = findById(QUANT_PRESETS, cfg.quantId);
  return q ? q.label : "自定义 " + fmtNum(cfg.bpw) + " bpw";
}

function kvLabel(cfg) {
  const k = findById(KV_PRECISIONS, cfg.kvId);
  return k ? k.label : fmtNum(cfg.kvBytesPerElem) + " B/元素";
}

export function formatMarkdownReport(config, result, quantMatrix) {
  const cfg = result && result.config ? result.config : normalizeConfig(config);
  const r = result || estimateMemory(cfg);
  const matrix = quantMatrix || compareQuantizations(cfg);
  const lines = [];
  lines.push("### quant-fit 估算：" + modelLabel(cfg) + " @ " + quantLabel(cfg));
  lines.push("");
  lines.push("| 项目 | 值 |");
  lines.push("| --- | --- |");
  lines.push("| 模型 | " + modelLabel(cfg) + "（总参数 " + fmtNum(cfg.totalParamsB) + "B，激活 " + fmtNum(cfg.activeParamsB) + "B） |");
  lines.push("| 结构 | " + cfg.layers + " 层，hidden " + cfg.hiddenSize + "，" + cfg.numHeads + " 头 / " + cfg.numKvHeads + " KV 头 |");
  lines.push("| 硬件 | " + hardwareLabel(cfg) + "（可用 " + fmtGiB(cfg.usableVramGiB) + " GiB，带宽 " + fmtNum(cfg.bandwidthGBs) + " GB/s） |");
  lines.push("| 量化 | " + quantLabel(cfg) + "（" + fmtNum(cfg.bpw) + " bpw），KV " + kvLabel(cfg) + " |");
  lines.push("| 上下文 / 并发 | " + fmtInt(cfg.contextLength) + " / " + cfg.concurrency + " |");
  lines.push("| 权重 | " + fmtGiB(r.weightsGiB) + " GiB |");
  lines.push("| KV 缓存 | " + fmtGiB(r.kvCacheGiB) + " GiB |");
  lines.push("| 运行时开销 | " + fmtGiB(r.overheadGiB) + " GiB |");
  lines.push("| 合计 | " + fmtGiB(r.totalGiB) + " GiB（占用 " + (r.utilization * 100).toFixed(1) + "%，" + STATUS_TEXT[r.status] + "） |");
  lines.push("| 最大上下文 | " + fmtInt(r.maxContext) + " tokens |");
  lines.push("| 解码速度 | 约 " + r.decodeTokPerSec.low.toFixed(1) + "–" + r.decodeTokPerSec.high.toFixed(1) + " tok/s（上限 " + r.decodeCeilingTokPerSec.toFixed(1) + "） |");
  lines.push("");
  lines.push("| 量化 | bpw | 权重 GiB | KV GiB | 合计 GiB | 状态 | 解码 tok/s |");
  lines.push("| --- | --- | --- | --- | --- | --- | --- |");
  for (const q of matrix) {
    const mark = q.quantId === cfg.quantId ? " ◀" : "";
    lines.push(
      "| " + q.label + mark + " | " + fmtNum(q.bpw) + " | " + fmtGiB(q.weightsGiB) + " | " + fmtGiB(q.kvCacheGiB) + " | " + fmtGiB(q.totalGiB) + " | " + STATUS_TEXT[q.status] + " | " + q.decodeTokPerSec.low.toFixed(1) + "–" + q.decodeTokPerSec.high.toFixed(1) + " |",
    );
  }
  lines.push("");
  lines.push("> 理论估算，实际占用和速度受推理框架、内核实现影响。");
  return lines.join("\n");
}
