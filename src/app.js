import { MODEL_PRESETS, HARDWARE_PRESETS, QUANT_PRESETS, KV_PRECISIONS, DEFAULT_CONFIG } from "./presets.js";
import {
  normalizeConfig,
  applyModelPreset,
  applyHardwarePreset,
  applyQuantPreset,
  applyKvPreset,
  estimateMemory,
  compareQuantizations,
  buildContextCurve,
  encodeStateToHash,
  decodeStateFromHash,
  formatMarkdownReport,
  STATUS_TEXT,
  LIMITS,
} from "./calc.js";
import { renderQuantChartSvg, renderContextCurveSvg } from "./charts.js";

const $ = (id) => document.getElementById(id);

let state = decodeStateFromHash(location.hash);

function fillSelect(sel, items, extra) {
  sel.innerHTML = "";
  for (const it of items) {
    const o = document.createElement("option");
    o.value = it.id;
    o.textContent = it.label;
    sel.appendChild(o);
  }
  if (extra) {
    const o = document.createElement("option");
    o.value = extra.id;
    o.textContent = extra.label;
    sel.appendChild(o);
  }
}

fillSelect($("model-select"), MODEL_PRESETS, { id: "custom", label: "自定义模型" });
fillSelect($("hardware-select"), HARDWARE_PRESETS.filter((h) => h.id !== "custom"), { id: "custom", label: "自定义硬件" });
fillSelect($("quant-select"), QUANT_PRESETS, { id: "custom", label: "自定义 bpw" });
fillSelect($("kv-select"), KV_PRECISIONS);

const fmt = (n, d = 2) => (Number.isFinite(n) ? n.toFixed(d) : "-");
const fmtInt = (n) => (Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "-");

function syncInputs() {
  const s = state;
  $("model-select").value = s.modelId;
  $("hardware-select").value = s.hardwareId;
  $("quant-select").value = s.quantId;
  $("kv-select").value = KV_PRECISIONS.some((k) => k.id === s.kvId) ? s.kvId : "fp16";
  $("in-total").value = s.totalParamsB;
  $("in-active").value = s.activeParamsB;
  $("in-layers").value = s.layers;
  $("in-hidden").value = s.hiddenSize;
  $("in-heads").value = s.numHeads;
  $("in-kvheads").value = s.numKvHeads;
  $("in-vram").value = s.usableVramGiB;
  $("in-bw").value = s.bandwidthGBs;
  $("in-bpw").value = s.bpw;
  $("bpw-slider").value = Math.min(16, s.bpw);
  $("in-ctx").value = s.contextLength;
  $("ctx-slider").value = Math.log2(s.contextLength);
  $("in-conc").value = s.concurrency;
  $("conc-slider").value = Math.min(64, s.concurrency);
}

function renderStack(r) {
  const scale = Math.max(r.usableVramGiB, r.totalGiB);
  const pct = (v) => (v / scale) * 100 + "%";
  const bar = $("stack-bar");
  bar.innerHTML =
    '<div class="seg weights" style="width:' + pct(r.weightsGiB) + '"></div>' +
    '<div class="seg kv" style="width:' + pct(r.kvCacheGiB) + '"></div>' +
    '<div class="seg overhead" style="width:' + pct(r.overheadGiB) + '"></div>' +
    '<div class="ceiling" style="left:' + pct(r.usableVramGiB) + '"></div>';
  $("stack-legend").innerHTML =
    '<span><i style="background:#4b6cb7"></i>权重 ' + fmt(r.weightsGiB) + " GiB</span>" +
    '<span><i style="background:#6fb3d9"></i>KV 缓存 ' + fmt(r.kvCacheGiB) + " GiB</span>" +
    '<span><i style="background:#c9ced6"></i>运行时开销 ' + fmt(r.overheadGiB) + " GiB</span>" +
    '<span><i style="background:#d64545"></i>可用 ' + fmt(r.usableVramGiB) + " GiB</span>";
}

function renderTable(matrix) {
  const tb = $("quant-table").querySelector("tbody");
  tb.innerHTML = "";
  for (const q of matrix) {
    const tr = document.createElement("tr");
    tr.dataset.quantId = q.quantId;
    tr.tabIndex = 0;
    if (q.quantId === state.quantId) tr.classList.add("active");
    const cells = [
      q.label,
      String(q.bpw),
      fmt(q.weightsGiB),
      fmt(q.kvCacheGiB),
      fmt(q.overheadGiB),
      fmt(q.totalGiB),
      (q.utilization * 100).toFixed(1) + "%",
      null,
      fmtInt(q.maxContext),
      fmt(q.decodeTokPerSec.low, 1) + "–" + fmt(q.decodeTokPerSec.high, 1),
    ];
    cells.forEach((c, i) => {
      const td = document.createElement("td");
      if (i === 7) {
        const b = document.createElement("span");
        b.className = "badge " + q.status;
        b.textContent = STATUS_TEXT[q.status];
        td.appendChild(b);
      } else {
        td.textContent = c;
      }
      tr.appendChild(td);
    });
    tb.appendChild(tr);
  }
}

let lastResult = null;
let lastMatrix = null;

function render(updateInputs = true) {
  state = normalizeConfig(state);
  const r = estimateMemory(state);
  const matrix = compareQuantizations(state);
  const curve = buildContextCurve(state);
  lastResult = r;
  lastMatrix = matrix;

  if (updateInputs) syncInputs();

  const card = $("kpi-status-card");
  card.className = "kpi status " + r.status;
  $("kpi-status").textContent = STATUS_TEXT[r.status];
  $("kpi-util").textContent = "占用可用显存 " + (r.utilization * 100).toFixed(1) + "%";
  $("kpi-total").textContent = fmt(r.totalGiB);
  $("kpi-free").textContent = r.freeGiB >= 0 ? "剩余 " + fmt(r.freeGiB) + " GiB" : "超出 " + fmt(-r.freeGiB) + " GiB";
  $("kpi-weights").textContent = fmt(r.weightsGiB);
  $("kpi-bpw").textContent = state.bpw + " bpw · 总参数 " + state.totalParamsB + "B";
  $("kpi-kv").textContent = fmt(r.kvCacheGiB);
  $("kpi-kvpt").textContent = fmt(r.kvBytesPerToken / 1024, 1) + " KiB/token · headDim " + fmt(r.headDim, r.headDim % 1 ? 1 : 0);
  $("kpi-maxctx").textContent = fmtInt(r.maxContext);
  $("kpi-tps").textContent = fmt(r.decodeTokPerSec.low, 1) + "–" + fmt(r.decodeTokPerSec.high, 1);
  $("kpi-tps-note").textContent =
    "理论上限 " + fmt(r.decodeCeilingTokPerSec, 1) + (state.concurrency > 1 ? " · 并发聚合 " + fmt(r.batchTokPerSec.low, 0) + "–" + fmt(r.batchTokPerSec.high, 0) : "");

  renderStack(r);
  $("quant-chart").innerHTML = renderQuantChartSvg(matrix, state.usableVramGiB, state.quantId);
  $("context-chart").innerHTML = renderContextCurveSvg(curve, state.usableVramGiB, state.contextLength);
  renderTable(matrix);

  const hash = encodeStateToHash(state);
  if (location.hash !== hash) history.replaceState(null, "", hash);
}

function selectQuant(id) {
  if (!QUANT_PRESETS.some((q) => q.id === id)) return;
  state = applyQuantPreset(state, id);
  render();
}

// 控件事件
$("model-select").addEventListener("change", (e) => {
  if (e.target.value === "custom") state = { ...state, modelId: "custom" };
  else state = applyModelPreset(state, e.target.value);
  render();
});
$("hardware-select").addEventListener("change", (e) => {
  state = applyHardwarePreset(state, e.target.value);
  render();
});
$("quant-select").addEventListener("change", (e) => {
  if (e.target.value !== "custom") state = applyQuantPreset(state, e.target.value);
  render();
});
$("kv-select").addEventListener("change", (e) => {
  state = applyKvPreset(state, e.target.value);
  render();
});

const MODEL_FIELDS = { "in-total": "totalParamsB", "in-active": "activeParamsB", "in-layers": "layers", "in-hidden": "hiddenSize", "in-heads": "numHeads", "in-kvheads": "numKvHeads" };
for (const [id, key] of Object.entries(MODEL_FIELDS)) {
  $(id).addEventListener("change", (e) => {
    const next = { ...state, [key]: e.target.value, modelId: "custom" };
    state = normalizeConfig(next);
    // 改回与某个预设完全一致时恢复预设名
    const m = MODEL_PRESETS.find((p) => p.totalParamsB === state.totalParamsB && p.activeParamsB === state.activeParamsB && p.layers === state.layers && p.hiddenSize === state.hiddenSize && p.numHeads === state.numHeads && p.numKvHeads === state.numKvHeads);
    if (m) state.modelId = m.id;
    render();
  });
}
for (const [id, key] of [["in-vram", "usableVramGiB"], ["in-bw", "bandwidthGBs"]]) {
  $(id).addEventListener("change", (e) => {
    state = normalizeConfig({ ...state, [key]: e.target.value, hardwareId: "custom" });
    const h = HARDWARE_PRESETS.find((p) => p.id !== "custom" && p.usableGiB === state.usableVramGiB && p.bandwidthGBs === state.bandwidthGBs);
    if (h) state.hardwareId = h.id;
    render();
  });
}
function setBpw(v) {
  state = normalizeConfig({ ...state, bpw: v, quantId: "custom" });
  const q = QUANT_PRESETS.find((p) => p.bpw === state.bpw);
  if (q) state.quantId = q.id;
  render();
}
$("in-bpw").addEventListener("change", (e) => setBpw(e.target.value));
$("bpw-slider").addEventListener("input", (e) => setBpw(e.target.value));

function setCtx(v) {
  state = normalizeConfig({ ...state, contextLength: v });
  render();
}
$("in-ctx").addEventListener("change", (e) => setCtx(e.target.value));
$("ctx-slider").addEventListener("input", (e) => setCtx(Math.round(Math.pow(2, Number(e.target.value)))));

function setConc(v) {
  state = normalizeConfig({ ...state, concurrency: v });
  render();
}
$("in-conc").addEventListener("change", (e) => setConc(e.target.value));
$("conc-slider").addEventListener("input", (e) => setConc(e.target.value));

$("quant-chart").addEventListener("click", (e) => {
  const g = e.target.closest("[data-quant-id]");
  if (g) selectQuant(g.dataset.quantId);
});
$("quant-chart").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const g = e.target.closest("[data-quant-id]");
  if (g) {
    e.preventDefault();
    selectQuant(g.dataset.quantId);
  }
});
$("quant-table").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-quant-id]");
  if (tr) selectQuant(tr.dataset.quantId);
});
$("quant-table").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const tr = e.target.closest("tr[data-quant-id]");
  if (tr) {
    e.preventDefault();
    selectQuant(tr.dataset.quantId);
  }
});

window.addEventListener("hashchange", () => {
  state = decodeStateFromHash(location.hash);
  render();
});

let toastTimer = 0;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 1800);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    ta.remove();
    return ok;
  }
}

$("btn-copy-md").addEventListener("click", async () => {
  const ok = await copyText(formatMarkdownReport(state, lastResult, lastMatrix));
  toast(ok ? "已复制 Markdown 摘要" : "复制失败，请手动复制");
});
$("btn-copy-link").addEventListener("click", async () => {
  const url = location.origin + location.pathname + encodeStateToHash(state);
  const ok = await copyText(url);
  toast(ok ? "已复制分享链接" : "复制失败，请手动复制地址栏");
});
$("btn-export-svg").addEventListener("click", () => {
  const svg = renderQuantChartSvg(lastMatrix, state.usableVramGiB, state.quantId);
  const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "quant-fit-" + state.modelId + "-" + state.quantId + ".svg";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  toast("已导出量化对比 SVG");
});
$("btn-reset").addEventListener("click", () => {
  state = { ...DEFAULT_CONFIG };
  render();
  toast("已重置为默认");
});

render();
