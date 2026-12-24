// 公开的通用模型结构参数，仅用于估算，不对应特定厂商发布
export const MODEL_PRESETS = [
  { id: "reasoning-26b", label: "26B Reasoning (GQA)", totalParamsB: 26, activeParamsB: 26, layers: 48, hiddenSize: 5120, numHeads: 40, numKvHeads: 8 },
  { id: "dense-7b", label: "7B Dense", totalParamsB: 7.6, activeParamsB: 7.6, layers: 32, hiddenSize: 4096, numHeads: 32, numKvHeads: 8 },
  { id: "dense-14b", label: "14B Dense", totalParamsB: 14.8, activeParamsB: 14.8, layers: 48, hiddenSize: 5120, numHeads: 40, numKvHeads: 8 },
  { id: "dense-32b", label: "32B Dense", totalParamsB: 32.8, activeParamsB: 32.8, layers: 64, hiddenSize: 5120, numHeads: 40, numKvHeads: 8 },
  { id: "dense-70b", label: "70B Dense", totalParamsB: 70.6, activeParamsB: 70.6, layers: 80, hiddenSize: 8192, numHeads: 64, numKvHeads: 8 },
  { id: "moe-8x7b", label: "8×7B MoE (47B / 13B 激活)", totalParamsB: 46.7, activeParamsB: 12.9, layers: 32, hiddenSize: 4096, numHeads: 32, numKvHeads: 8 },
  { id: "moe-120b", label: "120B MoE (120B / 12B 激活)", totalParamsB: 120, activeParamsB: 12, layers: 60, hiddenSize: 5120, numHeads: 40, numKvHeads: 8 },
];

export const DEFAULT_MODEL_ID = "reasoning-26b";

// 统一内存按约 75% 作为可用预算；独显按标称显存计
export const HARDWARE_PRESETS = [
  { id: "mac-16", label: "Mac Apple Silicon 16GB", group: "Mac", memoryGiB: 16, usableGiB: 12, bandwidthGBs: 150, unified: true },
  { id: "mac-36", label: "Mac Apple Silicon 36GB", group: "Mac", memoryGiB: 36, usableGiB: 27, bandwidthGBs: 273, unified: true },
  { id: "mac-64", label: "Mac Apple Silicon 64GB", group: "Mac", memoryGiB: 64, usableGiB: 48, bandwidthGBs: 400, unified: true },
  { id: "mac-128", label: "Mac Apple Silicon 128GB", group: "Mac", memoryGiB: 128, usableGiB: 96, bandwidthGBs: 546, unified: true },
  { id: "rtx-4060", label: "RTX 4060 8GB", group: "GPU", memoryGiB: 8, usableGiB: 8, bandwidthGBs: 272, unified: false },
  { id: "rtx-4070", label: "RTX 4070 12GB", group: "GPU", memoryGiB: 12, usableGiB: 12, bandwidthGBs: 504, unified: false },
  { id: "rtx-4090", label: "RTX 4090 24GB", group: "GPU", memoryGiB: 24, usableGiB: 24, bandwidthGBs: 1008, unified: false },
  { id: "rtx-5090", label: "RTX 5090 32GB", group: "GPU", memoryGiB: 32, usableGiB: 32, bandwidthGBs: 1792, unified: false },
  { id: "h100-80", label: "H100 80GB", group: "GPU", memoryGiB: 80, usableGiB: 80, bandwidthGBs: 3350, unified: false },
  { id: "custom", label: "自定义硬件", group: "custom", memoryGiB: 0, usableGiB: 0, bandwidthGBs: 0, unified: false },
];

export const DEFAULT_HARDWARE_ID = "mac-36";

export const QUANT_PRESETS = [
  { id: "fp16", label: "FP16", bpw: 16.0 },
  { id: "q8_0", label: "Q8_0", bpw: 8.5 },
  { id: "fp8", label: "FP8", bpw: 8.0 },
  { id: "q6_k", label: "Q6_K", bpw: 6.56 },
  { id: "q5_k_m", label: "Q5_K_M", bpw: 5.68 },
  { id: "q4_k_m", label: "Q4_K_M", bpw: 4.85 },
  { id: "q3_k_m", label: "Q3_K_M", bpw: 3.91 },
  { id: "iq2_xs", label: "IQ2_XS", bpw: 2.31 },
  { id: "bit158", label: "1.58-bit", bpw: 1.6 },
];

export const DEFAULT_QUANT_ID = "q4_k_m";

// q8_0 按 34 字节/32 元素，q4_0 按 18 字节/32 元素
export const KV_PRECISIONS = [
  { id: "fp16", label: "FP16 KV", bytesPerElem: 2.0 },
  { id: "q8_0", label: "Q8_0 KV", bytesPerElem: 1.0625 },
  { id: "q4_0", label: "Q4_0 KV", bytesPerElem: 0.5625 },
];

export const DEFAULT_KV_ID = "fp16";

export const CONTEXT_POINTS = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

export const DEFAULT_CONFIG = {
  modelId: DEFAULT_MODEL_ID,
  hardwareId: DEFAULT_HARDWARE_ID,
  quantId: DEFAULT_QUANT_ID,
  kvId: DEFAULT_KV_ID,
  totalParamsB: 26,
  activeParamsB: 26,
  layers: 48,
  hiddenSize: 5120,
  numHeads: 40,
  numKvHeads: 8,
  bpw: 4.85,
  kvBytesPerElem: 2.0,
  usableVramGiB: 27,
  bandwidthGBs: 273,
  contextLength: 8192,
  concurrency: 1,
};

export function findById(list, id) {
  return list.find((x) => x.id === id) || null;
}
