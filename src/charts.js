const STATUS_COLOR = { fit: "#2e9e5b", tight: "#d9911b", oom: "#d64545" };
const KV_COLOR = { fp16: "#3b6fd8", q8_0: "#2e9e5b", q4_0: "#b056c8" };

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function n1(v) {
  return Math.round(v * 10) / 10;
}

function niceMax(v) {
  if (v <= 0) return 1;
  const exp = Math.pow(10, Math.floor(Math.log10(v)));
  const f = v / exp;
  const step = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return step * exp;
}

function ctxLabel(c) {
  return c >= 1024 ? Math.round(c / 1024) + "K" : String(c);
}

// 横向堆叠条形图：权重 + KV + 开销，竖虚线为硬件可用显存
export function renderQuantChartSvg(quantMatrix, usableVramGiB, activeQuantId) {
  const W = 760;
  const rowH = 34;
  const top = 46;
  const left = 86;
  const right = 150;
  const bottom = 40;
  const H = top + quantMatrix.length * rowH + bottom;
  const plotW = W - left - right;
  const maxTotal = Math.max(usableVramGiB, ...quantMatrix.map((q) => q.totalGiB));
  const xMax = niceMax(maxTotal * 1.05);
  const x = (g) => left + (g / xMax) * plotW;

  const out = [];
  out.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="各量化档位显存占用对比" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">');
  out.push('<rect width="' + W + '" height="' + H + '" fill="#ffffff"/>');

  // 图例
  const legend = [["权重", "#4b6cb7"], ["KV 缓存", "#6fb3d9"], ["运行时开销", "#c9ced6"]];
  legend.forEach(([t, c], i) => {
    const lx = left + i * 110;
    out.push('<rect x="' + lx + '" y="14" width="12" height="12" rx="2" fill="' + c + '"/>');
    out.push('<text x="' + (lx + 17) + '" y="24" fill="#333">' + t + "</text>");
  });
  out.push('<line x1="' + (left + 340) + '" y1="20" x2="' + (left + 364) + '" y2="20" stroke="#d64545" stroke-width="2" stroke-dasharray="5 3"/>');
  out.push('<text x="' + (left + 370) + '" y="24" fill="#333">可用显存 ' + n1(usableVramGiB) + " GiB</text>");

  // 纵向网格
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const g = (xMax / ticks) * i;
    const gx = n1(x(g));
    out.push('<line x1="' + gx + '" y1="' + top + '" x2="' + gx + '" y2="' + (H - bottom) + '" stroke="#eceef2"/>');
    out.push('<text x="' + gx + '" y="' + (H - bottom + 16) + '" text-anchor="middle" fill="#666">' + n1(g) + "</text>");
  }
  out.push('<text x="' + (left + plotW / 2) + '" y="' + (H - 6) + '" text-anchor="middle" fill="#666">GiB</text>');

  quantMatrix.forEach((q, i) => {
    const y = top + i * rowH + 6;
    const h = rowH - 12;
    const active = q.quantId === activeQuantId;
    const color = STATUS_COLOR[q.status] || "#666";
    out.push('<g class="quant-bar' + (active ? " active" : "") + '" data-quant-id="' + esc(q.quantId) + '" tabindex="0" role="button" aria-label="选择 ' + esc(q.label) + '" style="cursor:pointer">');
    out.push('<rect x="0" y="' + (y - 5) + '" width="' + W + '" height="' + rowH + '" fill="' + (active ? "#eef3ff" : "transparent") + '"/>');
    out.push('<text x="' + (left - 8) + '" y="' + (y + h / 2 + 4) + '" text-anchor="end" fill="#222" font-weight="' + (active ? "700" : "500") + '">' + esc(q.label) + "</text>");
    let cx = left;
    const segs = [[q.weightsGiB, "#4b6cb7"], [q.kvCacheGiB, "#6fb3d9"], [q.overheadGiB, "#c9ced6"]];
    for (const [v, c] of segs) {
      const w = Math.max(0, x(v) - left);
      out.push('<rect x="' + n1(cx) + '" y="' + y + '" width="' + n1(w) + '" height="' + h + '" fill="' + c + '"/>');
      cx += w;
    }
    if (active) out.push('<rect x="' + left + '" y="' + y + '" width="' + n1(Math.max(0, cx - left)) + '" height="' + h + '" fill="none" stroke="#1f3f8f" stroke-width="2"/>');
    const tx = Math.min(cx + 6, W - right + 4);
    out.push('<text x="' + n1(tx) + '" y="' + (y + h / 2 + 4) + '" fill="' + color + '" font-weight="600">' + n1(q.totalGiB) + " GiB · " + Math.round(q.decodeTokPerSec.low) + "–" + Math.round(q.decodeTokPerSec.high) + " tok/s</text>");
    out.push("</g>");
  });

  const lx = n1(x(usableVramGiB));
  out.push('<line class="ceiling" x1="' + lx + '" y1="' + (top - 6) + '" x2="' + lx + '" y2="' + (H - bottom + 2) + '" stroke="#d64545" stroke-width="2" stroke-dasharray="6 4"/>');
  out.push("</svg>");
  return out.join("");
}

// 上下文曲线：X 轴对数（2K–256K），Y 轴线性 GiB
export function renderContextCurveSvg(curveData, usableVramGiB, currentContext) {
  const W = 760;
  const H = 380;
  const left = 60;
  const right = 24;
  const top = 40;
  const bottom = 52;
  const plotW = W - left - right;
  const plotH = H - top - bottom;
  const pts = curveData.contextPoints;
  const minC = Math.min(...pts);
  const maxC = Math.max(...pts);
  const lx0 = Math.log2(minC);
  const lx1 = Math.log2(maxC);
  const x = (c) => {
    const cc = Math.min(maxC, Math.max(minC, c));
    return left + ((Math.log2(cc) - lx0) / (lx1 - lx0)) * plotW;
  };
  const maxY = Math.max(usableVramGiB * 1.1, ...curveData.series.flatMap((s) => s.points.map((p) => p.totalGiB)));
  const yMax = niceMax(maxY);
  const y = (g) => top + plotH - (Math.min(g, yMax) / yMax) * plotH;

  const out = [];
  out.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="上下文长度与总显存占用曲线" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">');
  out.push('<rect width="' + W + '" height="' + H + '" fill="#ffffff"/>');

  curveData.series.forEach((s, i) => {
    const lx = left + i * 110;
    out.push('<line x1="' + lx + '" y1="20" x2="' + (lx + 22) + '" y2="20" stroke="' + KV_COLOR[s.kvId] + '" stroke-width="3"/>');
    out.push('<text x="' + (lx + 27) + '" y="24" fill="#333">' + esc(s.label) + "</text>");
  });
  out.push('<line x1="' + (left + 340) + '" y1="20" x2="' + (left + 364) + '" y2="20" stroke="#d64545" stroke-width="2" stroke-dasharray="5 3"/>');
  out.push('<text x="' + (left + 370) + '" y="24" fill="#333">可用显存 ' + n1(usableVramGiB) + " GiB</text>");

  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const g = (yMax / yTicks) * i;
    const gy = n1(y(g));
    out.push('<line x1="' + left + '" y1="' + gy + '" x2="' + (W - right) + '" y2="' + gy + '" stroke="#eceef2"/>');
    out.push('<text x="' + (left - 8) + '" y="' + (gy + 4) + '" text-anchor="end" fill="#666">' + n1(g) + "</text>");
  }
  out.push('<text transform="translate(14 ' + (top + plotH / 2) + ') rotate(-90)" text-anchor="middle" fill="#666">总占用 GiB</text>');

  for (const c of pts) {
    const gx = n1(x(c));
    out.push('<line x1="' + gx + '" y1="' + top + '" x2="' + gx + '" y2="' + (top + plotH) + '" stroke="#f3f4f7"/>');
    out.push('<text x="' + gx + '" y="' + (top + plotH + 18) + '" text-anchor="middle" fill="#666">' + ctxLabel(c) + "</text>");
  }
  out.push('<text x="' + (left + plotW / 2) + '" y="' + (H - 8) + '" text-anchor="middle" fill="#666">上下文长度（tokens，对数刻度）</text>');

  for (const s of curveData.series) {
    const d = s.points.map((p, i) => (i ? "L" : "M") + n1(x(p.context)) + " " + n1(y(p.totalGiB))).join(" ");
    out.push('<path class="curve curve-' + esc(s.kvId) + '" d="' + d + '" fill="none" stroke="' + KV_COLOR[s.kvId] + '" stroke-width="2.5"/>');
    for (const p of s.points) {
      out.push('<circle cx="' + n1(x(p.context)) + '" cy="' + n1(y(p.totalGiB)) + '" r="3" fill="' + KV_COLOR[s.kvId] + '"><title>' + esc(s.label) + " @ " + ctxLabel(p.context) + ": " + p.totalGiB.toFixed(2) + " GiB</title></circle>");
    }
  }

  const ceilColor = "#d64545";
  const cy = n1(y(usableVramGiB));
  out.push('<line class="ceiling" x1="' + left + '" y1="' + cy + '" x2="' + (W - right) + '" y2="' + cy + '" stroke="' + ceilColor + '" stroke-width="2" stroke-dasharray="6 4"/>');

  if (currentContext) {
    const mx = n1(x(currentContext));
    out.push('<line class="current-context" x1="' + mx + '" y1="' + top + '" x2="' + mx + '" y2="' + (top + plotH) + '" stroke="#222" stroke-width="1.5" stroke-dasharray="3 3"/>');
    const anchor = mx > W - right - 80 ? "end" : "start";
    out.push('<text x="' + (anchor === "end" ? mx - 5 : mx + 5) + '" y="' + (top + 14) + '" text-anchor="' + anchor + '" fill="#222">当前 ' + ctxLabel(currentContext) + "</text>");
  }
  out.push("</svg>");
  return out.join("");
}
