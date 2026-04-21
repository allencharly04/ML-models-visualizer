"""
Visualizer component v1.1 — horizontal dataflow + live parameter recompute.

Major changes from v1:
1. Layout is HORIZONTAL (left-to-right), mirroring how dataflow actually
   works. Fits whole model on one screen with fit-to-view zoom.
2. Shaped nodes — rects for layers, pills for containers, circles for
   activations — so the diagram looks like a neural net, not a bullet list.
3. Curved Bezier edges; stroke width scales with parameter count so the
   "weight" of the model is visually apparent.
4. Hyperparameter sliders now genuinely recompute parameter counts in JS
   every time you drag. The counting math is ported client-side.
"""

import json
import streamlit.components.v1 as components


VISUALIZER_HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  :root {
    --bg:        #0e0f12;
    --panel:     #16181d;
    --panel-2:   #1c1f26;
    --line:      #2a2e38;
    --text:      #e8e6e1;
    --muted:     #8a8f99;
    --accent:    #ff6b35;
    --linear:    #4a9eff;
    --conv:      #ff6b35;
    --recurrent: #b87fff;
    --attention: #ffb84a;
    --norm:      #5fd4a8;
    --activation:#7a8090;
    --dropout:   #4a5060;
    --container: #3a3f4d;
    --xgboost:   #ffd54a;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text);
         font-family: 'IBM Plex Sans', -apple-system, sans-serif; overflow: hidden; }
  #root { width: 100vw; height: 100vh; display: flex; }

  #canvas {
    flex: 1; position: relative;
    background: radial-gradient(circle at 1px 1px, #1a1d24 1px, transparent 0) 0 0 / 28px 28px, var(--bg);
    overflow: auto;
  }
  #stage { position: relative; transform-origin: 0 0; transition: transform 0.15s ease-out; }
  #svg-main { position: absolute; top: 0; left: 0; overflow: visible; }

  #svg-main .node-rect, #svg-main .node-pill, #svg-main .node-circle {
    cursor: pointer; transition: filter 0.15s;
  }
  #svg-main .node-rect:hover, #svg-main .node-pill:hover, #svg-main .node-circle:hover {
    filter: brightness(1.3);
  }
  #svg-main .selected { filter: drop-shadow(0 0 8px rgba(255, 107, 53, 0.6)); }

  #svg-main text {
    fill: var(--text); font-family: 'IBM Plex Mono', monospace;
    pointer-events: none; user-select: none;
  }
  #svg-main text.node-label  { font-size: 11px; font-weight: 500; }
  #svg-main text.node-type   { font-size: 9px; fill: var(--muted);
                               text-transform: uppercase; letter-spacing: 0.06em; }
  #svg-main text.node-params { font-size: 9px; fill: var(--accent); font-weight: 500; }
  #svg-main text.container-label { font-size: 9px; fill: var(--muted);
                                   text-transform: uppercase; letter-spacing: 0.12em; }
  #svg-main .container-bg { fill: rgba(28, 31, 38, 0.6); stroke: var(--line);
                            stroke-dasharray: 3, 4; stroke-width: 1; pointer-events: none; }
  #svg-main .edge { fill: none; stroke: var(--line); opacity: 0.55;
                    transition: opacity 0.15s, stroke 0.15s; }
  #svg-main .edge.highlighted { stroke: var(--accent); opacity: 1; }
  #svg-main .edge-marker { fill: var(--line); }
  #svg-main .edge-marker.highlighted { fill: var(--accent); }

  #sidebar {
    width: 360px; flex-shrink: 0; background: var(--panel);
    border-left: 1px solid var(--line); padding: 24px 22px; overflow-y: auto;
  }
  .sidebar-title { font-family: 'Source Serif 4', Georgia, serif; font-size: 22px;
                   font-weight: 400; line-height: 1.2; margin-bottom: 4px; letter-spacing: -0.01em; }
  .sidebar-subtitle { font-family: 'IBM Plex Mono', monospace; font-size: 10px;
                      text-transform: uppercase; letter-spacing: 0.12em;
                      color: var(--muted); margin-bottom: 24px; }
  .sidebar-section { margin-bottom: 28px; }
  .sidebar-section h3 { font-family: 'IBM Plex Mono', monospace; font-size: 10px;
                        text-transform: uppercase; letter-spacing: 0.15em; color: var(--muted);
                        margin-bottom: 12px; padding-bottom: 6px; border-bottom: 1px solid var(--line); }
  .sidebar-section p { font-size: 13px; line-height: 1.55; margin-bottom: 8px; }
  .sidebar-section .muted { color: var(--muted); font-size: 12px; }

  .hparam { margin-bottom: 18px; }
  .hparam-label { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }
  .hparam-name { font-family: 'IBM Plex Mono', monospace; font-size: 11px; }
  .hparam-value { font-family: 'IBM Plex Mono', monospace; font-size: 12px;
                  color: var(--accent); font-weight: 500; }
  .hparam-delta { font-family: 'IBM Plex Mono', monospace; font-size: 10px;
                  color: var(--muted); margin-left: 6px; }
  .hparam-delta.up   { color: #5fd4a8; }
  .hparam-delta.down { color: #ff6b6b; }
  .hparam input[type=range] { -webkit-appearance: none; width: 100%; height: 2px;
                              background: var(--line); outline: none; }
  .hparam input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none; width: 12px; height: 12px;
    background: var(--accent); cursor: pointer; border-radius: 0; }
  .hparam input[type=range]::-moz-range-thumb {
    width: 12px; height: 12px; background: var(--accent);
    cursor: pointer; border-radius: 0; border: 0; }

  .layer-detail { background: var(--panel-2); padding: 16px;
                  border-left: 2px solid var(--accent); margin-bottom: 16px; }
  .layer-detail .layer-name { font-family: 'IBM Plex Mono', monospace; font-size: 14px; margin-bottom: 4px; }
  .layer-detail .layer-type { font-family: 'IBM Plex Mono', monospace; font-size: 10px;
                              text-transform: uppercase; letter-spacing: 0.1em;
                              color: var(--accent); margin-bottom: 12px; }
  .layer-detail .layer-desc { font-size: 13px; line-height: 1.55; margin-bottom: 12px; }
  .param-table { width: 100%; border-collapse: collapse;
                 font-family: 'IBM Plex Mono', monospace; font-size: 11px; }
  .param-table td { padding: 4px 0; border-bottom: 1px dashed var(--line); }
  .param-table td:first-child { color: var(--muted); }
  .param-table td:last-child  { text-align: right; }
  .forward-step { font-family: 'IBM Plex Mono', monospace; font-size: 11px;
                  color: var(--muted); padding: 6px 10px; background: var(--panel-2);
                  margin-bottom: 4px; border-left: 2px solid var(--line);
                  overflow-x: auto; white-space: nowrap; }
  .forward-step.uses-selected { border-left-color: var(--accent); color: var(--text); }

  #toolbar { position: absolute; top: 16px; left: 16px; z-index: 50;
             display: flex; gap: 8px; background: var(--panel);
             padding: 6px; border: 1px solid var(--line);
             font-family: 'IBM Plex Mono', monospace; font-size: 11px; }
  #toolbar button { background: transparent; color: var(--muted); border: 0;
                    padding: 6px 10px; cursor: pointer;
                    font-family: inherit; font-size: inherit;
                    text-transform: uppercase; letter-spacing: 0.05em; }
  #toolbar button:hover { color: var(--text); }
  #toolbar button.active { color: var(--accent); }

  #stats { position: absolute; bottom: 16px; left: 16px; z-index: 50;
           background: var(--panel); border: 1px solid var(--line);
           padding: 10px 14px; font-family: 'IBM Plex Mono', monospace;
           font-size: 11px; color: var(--muted);
           display: flex; gap: 20px; }
  #stats .stat-value { color: var(--accent); margin-left: 4px; }
  #stats .total-changed { color: #5fd4a8; }

  #zoom-controls { position: absolute; bottom: 16px; right: 16px; z-index: 50;
                   display: flex; flex-direction: column; gap: 4px; }
  #zoom-controls button { width: 32px; height: 32px; background: var(--panel);
                          border: 1px solid var(--line); color: var(--muted);
                          font-family: 'IBM Plex Mono', monospace; font-size: 14px; cursor: pointer; }
  #zoom-controls button:hover { color: var(--accent); }

  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--line); }
  ::-webkit-scrollbar-thumb:hover { background: var(--muted); }
</style>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500&family=Source+Serif+4:wght@400;500&display=swap" rel="stylesheet">
</head>
<body>
<div id="root">
  <div id="canvas">
    <div id="stage">
      <svg id="svg-main" xmlns="http://www.w3.org/2000/svg"></svg>
    </div>
    <div id="toolbar">
      <button id="btn-fit" class="active">FIT</button>
      <button id="btn-expand">EXPAND ALL</button>
      <button id="btn-collapse">COLLAPSE ALL</button>
    </div>
    <div id="stats"></div>
    <div id="zoom-controls">
      <button id="zoom-in">+</button>
      <button id="zoom-out">−</button>
      <button id="zoom-reset">◐</button>
    </div>
  </div>
  <div id="sidebar"><div id="sidebar-content"></div></div>
</div>

<script>
const MODEL_DATA = __MODEL_JSON__;

const state = {
  selectedLayer: null,
  expanded: new Set(),
  nodePositions: {},
  hparams: {},
  baselineParams: 0,
  zoom: 1,
};

// ============================================================
// Scope + parameter recompute (mirrors parser/model_parser.py)
// ============================================================

function evalInt(expr, scope, depth = 0) {
  if (expr === null || expr === undefined) return null;
  if (depth > 12) return null;   // guard against self-referential loops
  if (typeof expr === 'number') return Math.floor(expr);
  const s = String(expr).trim();
  if (!s) return null;
  if (/^-?\d+$/.test(s)) return parseInt(s);
  const bare = s.replace(/^self\./, '');
  if (scope.hasOwnProperty(bare)) {
    const v = scope[bare];
    if (typeof v === 'number') return Math.floor(v);
    // Self-reference like scope['input_dim'] == 'input_dim' → dead end
    if (typeof v === 'string' && v.trim() === bare) return null;
    return evalInt(v, scope, depth + 1);
  }
  const tern = s.match(/^(.+?)\s+if\s+.+?\s+else\s+(.+)$/);
  if (tern) {
    const a = evalInt(tern[1].trim(), scope, depth + 1);
    if (a !== null) return a;
    return evalInt(tern[2].trim(), scope, depth + 1);
  }
  try {
    const r = evalArith(s, scope, depth);
    if (r !== null && !isNaN(r)) return Math.floor(r);
  } catch (e) {}
  return null;
}

function evalArith(s, scope, depth = 0) {
  while (s.length > 2 && s[0] === '(' && s[s.length-1] === ')') {
    let depth2 = 0, wraps = true;
    for (let i = 0; i < s.length - 1; i++) {
      if (s[i] === '(') depth2++;
      else if (s[i] === ')') depth2--;
      if (depth2 === 0 && i < s.length - 1) { wraps = false; break; }
    }
    if (wraps) s = s.slice(1, -1).trim(); else break;
  }
  for (const ops of [['+', '-'], ['*', '//', '/']]) {
    let d = 0;
    for (let i = s.length - 1; i >= 0; i--) {
      const c = s[i];
      if (c === ')') d++;
      else if (c === '(') d--;
      else if (d === 0) {
        for (const op of ops) {
          if (s.substr(i, op.length) === op) {
            if (op === '/' && (s[i+1] === '/' || s[i-1] === '/')) continue;
            if (op === '-' && i === 0) continue;
            if (i > 0 && '+-*/'.includes(s[i-1]) && op.length === 1) continue;
            const L = evalInt(s.slice(0, i).trim(), scope, depth + 1);
            const R = evalInt(s.slice(i + op.length).trim(), scope, depth + 1);
            if (L === null || R === null) return null;
            if (op === '+')  return L + R;
            if (op === '-')  return L - R;
            if (op === '*')  return L * R;
            if (op === '//') return R !== 0 ? Math.floor(L / R) : null;
            if (op === '/')  return R !== 0 ? Math.floor(L / R) : null;
          }
        }
      }
    }
  }
  return null;
}

function computeLayerParams(layer, scope) {
  const t = layer.layer_type;
  const p = layer.params || {};
  const get = (...keys) => {
    for (const k of keys) {
      if (p.hasOwnProperty(k)) {
        const v = evalInt(p[k], scope);
        if (v !== null) return v;
      }
    }
    return null;
  };
  if (t === 'Linear' || t === 'Dense') {
    const i = get('in_features', '_arg0'), o = get('out_features', '_arg1');
    if (i && o) return i * o + o;
  } else if (t === 'Conv1d') {
    const i = get('in_channels', '_arg0'), o = get('out_channels', '_arg1');
    const k = get('kernel_size', '_arg2') || 3;
    if (i && o) return i * o * k + o;
  } else if (t === 'Conv2d') {
    const i = get('in_channels', '_arg0'), o = get('out_channels', '_arg1');
    const k = get('kernel_size', '_arg2') || 3;
    if (i && o) return i * o * k * k + o;
  } else if (t === 'GRU' || t === 'LSTM') {
    const i = get('input_size', '_arg0'), h = get('hidden_size', '_arg1');
    const nL = get('num_layers') || 1;
    const bidir = String(p.bidirectional || '').includes('True');
    const gm = t === 'LSTM' ? 4 : 3;
    if (i && h) return gm * (i * h + h * h + 2 * h) * nL * (bidir ? 2 : 1);
  } else if (t === 'Embedding') {
    const n = get('num_embeddings', '_arg0'), d = get('embedding_dim', '_arg1');
    if (n && d) return n * d;
  } else if (t === 'LayerNorm') {
    const n = get('normalized_shape', '_arg0');
    if (n) return 2 * n;
  } else if (t === 'BatchNorm1d' || t === 'BatchNorm2d') {
    const n = get('num_features', '_arg0');
    if (n) return 2 * n;
  }
  return 0;
}

function recomputeAllParams(layers, scope) {
  let total = 0;
  for (const layer of layers) {
    layer._computedParams = computeLayerParams(layer, scope);
    total += layer._computedParams;
    if (layer.children && layer.children.length) {
      total += recomputeAllParams(layer.children, scope);
    }
  }
  return total;
}

function currentScope() {
  const scope = {};
  // Prefer the fully-resolved scope from the parser (includes self.x = <expr>
  // body assignments). Fall back to init_args if resolved_scope isn't present.
  const source = MODEL_DATA.resolved_scope || MODEL_DATA.init_args || {};
  // Two-pass resolution: strings referencing other names need prior names resolved.
  // First pass: put in all numeric literals and already-resolved ints.
  for (const [k, v] of Object.entries(source)) {
    if (v !== null && v !== undefined) {
      if (typeof v === 'number') { scope[k] = Math.floor(v); continue; }
      const direct = parseInt(v);
      if (!isNaN(direct) && String(direct) === String(v).trim()) scope[k] = direct;
      else scope[k] = v;   // keep expression string
    }
  }
  // Second pass: evaluate remaining expressions against partial scope.
  // Iterate a few times for chained dependencies (gru_output_dim = hidden_dim * 2).
  for (let pass = 0; pass < 4; pass++) {
    let changed = false;
    for (const [k, v] of Object.entries(scope)) {
      if (typeof v === 'string') {
        const n = evalInt(v, scope);
        if (n !== null) { scope[k] = n; changed = true; }
      }
    }
    if (!changed) break;
  }
  // Slider overrides last
  for (const [k, v] of Object.entries(state.hparams)) scope[k] = v;
  return scope;
}

function initHparams() {
  for (const [k, v] of Object.entries(MODEL_DATA.init_args || {})) {
    const n = parseInt(v);
    if (!isNaN(n)) state.hparams[k] = n;
  }
  state.baselineParams = recomputeAllParams(MODEL_DATA.layers || [], currentScope());
}

// ============================================================
// Layout — horizontal
// ============================================================

const ACTIVATIONS = new Set(['ReLU', 'GELU', 'Tanh', 'Sigmoid', 'LeakyReLU', 'SiLU', 'Softmax']);
const CONTAINERS  = new Set(['Sequential', 'ModuleList', 'ModuleDict']);

function nodeShape(layer) {
  if (CONTAINERS.has(layer.layer_type))  return 'pill';
  if (ACTIVATIONS.has(layer.layer_type)) return 'circle';
  return 'rect';
}

function computeLayout() {
  const positions = {};
  const NODE_W = 150, NODE_H = 60, ACTIV_R = 18;
  const COL_GAP = 52, CONTAINER_PAD_X = 24, CONTAINER_PAD_Y = 32, PADDING = 60;

  function place(layer, path, x, y) {
    const isContainer = CONTAINERS.has(layer.layer_type);
    const isExpanded = state.expanded.has(path);
    const shape = nodeShape(layer);

    if (isContainer && isExpanded && layer.children && layer.children.length) {
      let cx = x + CONTAINER_PAD_X;
      let maxH = 0;
      const childPaths = [];
      layer.children.forEach((c, i) => {
        const cp = path + '/' + i;
        const d = place(c, cp, cx, y + CONTAINER_PAD_Y);
        childPaths.push(cp);
        cx += d.w + COL_GAP;
        maxH = Math.max(maxH, d.h);
      });
      cx -= COL_GAP;
      const w = (cx + CONTAINER_PAD_X) - x;
      const h = maxH + CONTAINER_PAD_Y * 2;
      positions[path] = {
        x, y, w, h, shape: 'pill', isContainer: true, isExpanded: true,
        containerChildPaths: childPaths,
        anchorLeft: { x, y: y + h/2 },
        anchorRight: { x: x + w, y: y + h/2 },
      };
      return { w, h };
    }

    if (shape === 'circle') {
      const ax = x + NODE_W/2, ay = y + NODE_H/2;
      positions[path] = {
        x: ax - ACTIV_R, y: ay - ACTIV_R, w: ACTIV_R*2, h: ACTIV_R*2,
        shape: 'circle', isContainer,
        anchorLeft:  { x: ax - ACTIV_R, y: ay },
        anchorRight: { x: ax + ACTIV_R, y: ay },
      };
      return { w: NODE_W, h: NODE_H };
    } else if (shape === 'pill') {
      positions[path] = {
        x, y, w: NODE_W, h: NODE_H, shape: 'pill',
        isContainer: true, isExpanded: false,
        anchorLeft:  { x, y: y + NODE_H/2 },
        anchorRight: { x: x + NODE_W, y: y + NODE_H/2 },
      };
      return { w: NODE_W, h: NODE_H };
    } else {
      positions[path] = {
        x, y, w: NODE_W, h: NODE_H, shape: 'rect', isContainer: false,
        anchorLeft:  { x, y: y + NODE_H/2 },
        anchorRight: { x: x + NODE_W, y: y + NODE_H/2 },
      };
      return { w: NODE_W, h: NODE_H };
    }
  }

  let cx = PADDING, maxH = 0;
  (MODEL_DATA.layers || []).forEach((l, i) => {
    const path = l.name || ('layer_' + i);
    const d = place(l, path, cx, PADDING);
    cx += d.w + COL_GAP;
    maxH = Math.max(maxH, d.h);
  });
  cx -= COL_GAP;

  state.nodePositions = positions;
  state.canvasWidth  = cx + PADDING;
  state.canvasHeight = Math.max(400, PADDING * 2 + maxH);
  return positions;
}

function findLayerByPath(path) {
  const parts = path.split('/');
  let layer = (MODEL_DATA.layers || []).find(l => (l.name || '') === parts[0]);
  if (!layer) return null;
  for (let i = 1; i < parts.length; i++) {
    const idx = parseInt(parts[i]);
    if (!layer.children || isNaN(idx) || !layer.children[idx]) return null;
    layer = layer.children[idx];
  }
  return layer;
}

function layerColor(type) {
  const m = {
    Linear: 'linear', Dense: 'linear',
    Conv1d: 'conv', Conv2d: 'conv', Conv3d: 'conv', ConvTranspose2d: 'conv',
    GRU: 'recurrent', LSTM: 'recurrent', RNN: 'recurrent',
    MultiheadAttention: 'attention', TransformerEncoder: 'attention',
    TransformerDecoder: 'attention', TransformerEncoderLayer: 'attention',
    LayerNorm: 'norm', BatchNorm1d: 'norm', BatchNorm2d: 'norm',
    GroupNorm: 'norm', InstanceNorm2d: 'norm',
    ReLU: 'activation', GELU: 'activation', LeakyReLU: 'activation',
    Tanh: 'activation', Sigmoid: 'activation', Softmax: 'activation', SiLU: 'activation',
    Dropout: 'dropout', Dropout2d: 'dropout',
    Sequential: 'container', ModuleList: 'container', ModuleDict: 'container',
    XGBRegressor: 'xgboost', XGBClassifier: 'xgboost',
  };
  return `var(--${m[type] || 'muted'})`;
}

function computeTotalParams(layer) {
  let t = layer._computedParams || 0;
  if (layer.children) layer.children.forEach(c => t += computeTotalParams(c));
  return t;
}

function truncate(s, n) {
  s = String(s);
  return s.length > n ? s.slice(0, n - 1) + '…' : s;
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ============================================================
// Rendering
// ============================================================

function render() {
  // Ensure params are computed before anything else touches ._computedParams
  recomputeAllParams(MODEL_DATA.layers || [], currentScope());
  computeLayout();
  renderSvg();
  renderSidebar();
  renderStats();
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function renderSvg() {
  const svg = document.getElementById('svg-main');
  svg.setAttribute('width', state.canvasWidth);
  svg.setAttribute('height', state.canvasHeight);
  svg.innerHTML = '';

  const defs = svgEl('defs');
  defs.innerHTML = `
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 0 L 10 5 L 0 10 z" class="edge-marker"/>
    </marker>
    <marker id="arr-hi" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 0 L 10 5 L 0 10 z" class="edge-marker highlighted"/>
    </marker>`;
  svg.appendChild(defs);

  // Container backdrops
  const bg = svgEl('g');
  for (const [path, pos] of Object.entries(state.nodePositions)) {
    if (pos.isExpanded) {
      bg.appendChild(svgEl('rect', {
        x: pos.x, y: pos.y, width: pos.w, height: pos.h,
        rx: 14, class: 'container-bg',
      }));
      const layer = findLayerByPath(path);
      if (layer) {
        const label = svgEl('text', {
          x: pos.x + 12, y: pos.y + 18, class: 'container-label',
        });
        label.textContent = `${layer.layer_type} · ${layer.name || ''}`;
        bg.appendChild(label);
      }
    }
  }
  svg.appendChild(bg);

  // Edges
  const edges = svgEl('g');
  drawEdges(edges);
  svg.appendChild(edges);

  // Nodes
  const nodes = svgEl('g');
  for (const [path, pos] of Object.entries(state.nodePositions)) {
    drawNode(nodes, path, pos);
  }
  svg.appendChild(nodes);
}

function drawEdges(g) {
  const topLayers = MODEL_DATA.layers || [];
  const topNames = topLayers.map((l, i) => l.name || ('layer_' + i));

  // Forward-pass order wins if it references top-level layers
  let order = topNames;
  if (MODEL_DATA.forward_steps && MODEL_DATA.forward_steps.length) {
    const fw = [];
    MODEL_DATA.forward_steps.forEach(step => {
      (step.uses || []).forEach(u => {
        if (topNames.includes(u) && !fw.includes(u)) fw.push(u);
      });
    });
    if (fw.length >= 2) order = fw.concat(topNames.filter(n => !fw.includes(n)));
  }

  let maxP = 1;
  order.forEach(n => {
    const l = findLayerByPath(n);
    if (l) maxP = Math.max(maxP, computeTotalParams(l));
  });

  for (let i = 0; i < order.length - 1; i++) {
    const a = state.nodePositions[order[i]];
    const b = state.nodePositions[order[i + 1]];
    if (!a || !b) continue;
    const la = findLayerByPath(order[i]);
    const pc = la ? computeTotalParams(la) : 0;
    const thick = 1 + Math.sqrt(pc / maxP) * 3.5;
    const hi = state.selectedLayer && (
      state.selectedLayer === order[i] || state.selectedLayer === order[i+1] ||
      state.selectedLayer.startsWith(order[i]+'/') ||
      state.selectedLayer.startsWith(order[i+1]+'/')
    );
    drawCurve(g, a.anchorRight, b.anchorLeft, thick, hi);
  }

  for (const [path, pos] of Object.entries(state.nodePositions)) {
    if (!pos.isExpanded || !pos.containerChildPaths) continue;
    const kids = pos.containerChildPaths;
    for (let i = 0; i < kids.length - 1; i++) {
      const a = state.nodePositions[kids[i]];
      const b = state.nodePositions[kids[i + 1]];
      if (!a || !b) continue;
      const la = findLayerByPath(kids[i]);
      const pc = la ? computeTotalParams(la) : 0;
      const thick = 1 + Math.min(3, Math.sqrt(pc / 1000));
      drawCurve(g, a.anchorRight, b.anchorLeft, thick, false);
    }
  }
}

function drawCurve(g, from, to, thickness, hi) {
  const dx = Math.max(28, (to.x - from.x) * 0.5);
  const p = svgEl('path', {
    d: `M ${from.x} ${from.y} C ${from.x + dx} ${from.y}, ${to.x - dx} ${to.y}, ${to.x} ${to.y}`,
    class: 'edge' + (hi ? ' highlighted' : ''),
    'stroke-width': thickness,
    'marker-end': hi ? 'url(#arr-hi)' : 'url(#arr)',
  });
  g.appendChild(p);
}

function drawNode(group, path, pos) {
  const layer = findLayerByPath(path);
  if (!layer) return;
  const isSel = state.selectedLayer === path;
  const color = layerColor(layer.layer_type);
  const g = svgEl('g', { style: 'cursor:pointer;' });

  if (pos.shape === 'circle') {
    g.appendChild(svgEl('circle', {
      cx: pos.x + pos.w/2, cy: pos.y + pos.h/2, r: pos.w/2,
      fill: color, opacity: 0.9,
      stroke: isSel ? 'var(--accent)' : 'transparent',
      'stroke-width': 2,
      class: 'node-circle' + (isSel ? ' selected' : ''),
    }));
    const label = svgEl('text', {
      x: pos.x + pos.w/2, y: pos.y + pos.h + 14,
      'text-anchor': 'middle', class: 'node-type',
    });
    label.textContent = layer.layer_type;
    g.appendChild(label);
  } else if (pos.shape === 'pill' && !pos.isExpanded) {
    g.appendChild(svgEl('rect', {
      x: pos.x, y: pos.y, width: pos.w, height: pos.h, rx: pos.h/2,
      fill: 'var(--panel-2)', stroke: color,
      'stroke-width': isSel ? 2 : 1.5,
      class: 'node-pill' + (isSel ? ' selected' : ''),
    }));
    const name = svgEl('text', { x: pos.x + 14, y: pos.y + 22, class: 'node-label' });
    name.textContent = truncate(layer.name || layer.layer_type, 14);
    g.appendChild(name);
    const type = svgEl('text', { x: pos.x + 14, y: pos.y + 36, class: 'node-type' });
    type.textContent = layer.layer_type;
    g.appendChild(type);
    const cc = (layer.children || []).length;
    if (cc) {
      const m = svgEl('text', { x: pos.x + 14, y: pos.y + 50, class: 'node-params' });
      m.textContent = `${cc} child${cc === 1 ? '' : 'ren'} · click to expand`;
      g.appendChild(m);
    } else {
      const m = svgEl('text', { x: pos.x + 14, y: pos.y + 50, class: 'node-params' });
      m.setAttribute('fill', 'var(--muted)');
      m.textContent = 'dynamically built · not introspectable';
      g.appendChild(m);
    }
  } else if (pos.shape === 'pill' && pos.isExpanded) {
    // Invisible click-catcher on the container label area
    g.appendChild(svgEl('rect', {
      x: pos.x, y: pos.y, width: pos.w, height: 24,
      fill: 'transparent', class: 'node-pill',
      style: 'cursor:pointer;',
    }));
  } else {
    g.appendChild(svgEl('rect', {
      x: pos.x, y: pos.y, width: pos.w, height: pos.h, rx: 4,
      fill: 'var(--panel-2)', stroke: color,
      'stroke-width': isSel ? 2 : 1.5,
      class: 'node-rect' + (isSel ? ' selected' : ''),
    }));
    g.appendChild(svgEl('rect', {
      x: pos.x, y: pos.y, width: 3, height: pos.h, fill: color,
    }));
    const name = svgEl('text', { x: pos.x + 10, y: pos.y + 20, class: 'node-label' });
    name.textContent = truncate(layer.name || layer.layer_type, 16);
    g.appendChild(name);
    const type = svgEl('text', { x: pos.x + 10, y: pos.y + 34, class: 'node-type' });
    type.textContent = layer.layer_type;
    g.appendChild(type);
    const pc = layer._computedParams || 0;
    if (pc > 0) {
      const params = svgEl('text', { x: pos.x + 10, y: pos.y + 50, class: 'node-params' });
      params.textContent = pc.toLocaleString() + ' params';
      g.appendChild(params);
    }
  }

  g.onclick = (e) => {
    e.stopPropagation();
    if (pos.isContainer) {
      if (state.expanded.has(path)) state.expanded.delete(path);
      else state.expanded.add(path);
    }
    state.selectedLayer = path;
    render();
  };
  group.appendChild(g);
}

// ============================================================
// Sidebar
// ============================================================

function renderSidebar() {
  const m = MODEL_DATA;
  const sb = document.getElementById('sidebar-content');
  const scope = currentScope();
  const total = recomputeAllParams(m.layers || [], scope);

  // === Diagnostics: are there layers the parser couldn't introspect? ===
  // A Sequential with 0 children that has *args positional is typically
  // built dynamically (for loop + nn.Sequential(*layers)).
  const unparseable = [];
  function scanUnparseable(layers, path) {
    for (const l of layers) {
      const p = path ? path + '/' + l.name : l.name;
      if (['Sequential', 'ModuleList', 'ModuleDict'].includes(l.layer_type)
          && (!l.children || l.children.length === 0)) {
        const argStr = Object.entries(l.params || {})
          .filter(([k]) => k.startsWith('_arg'))
          .map(([, v]) => String(v)).join(', ');
        if (argStr.includes('*') || argStr.includes('for ') || argStr === '') {
          unparseable.push(l.name || l.layer_type);
        }
      }
      if (l.children) scanUnparseable(l.children, p);
    }
  }
  scanUnparseable(m.layers || [], '');

  // === Diagnostics: do any hyperparameters actually affect layer dimensions? ===
  // A hparam is "active" if some layer references it (by name) in its params.
  const hparamNames = Object.keys(m.init_args || {}).filter(k => {
    const n = parseInt((m.init_args || {})[k]);
    return !isNaN(n);
  });
  const activeHparams = new Set();
  function scanActive(layers) {
    for (const l of layers) {
      for (const [, v] of Object.entries(l.params || {})) {
        const vs = String(v);
        for (const hp of hparamNames) {
          // Word-boundary match so `dim` doesn't match `hidden_dim`
          if (new RegExp('\\b' + hp + '\\b').test(vs)) activeHparams.add(hp);
        }
      }
      if (l.children) scanActive(l.children);
    }
  }
  scanActive(m.layers || []);
  const inertHparams = hparamNames.filter(h => !activeHparams.has(h));

  let html = `
    <div class="sidebar-title">${escapeHtml(m.name)}</div>
    <div class="sidebar-subtitle">${m.framework} · ${(m.layers || []).length} layers · ${total.toLocaleString()} params</div>
  `;

  if (unparseable.length) {
    html += `
      <div class="sidebar-section" style="background:#2a1f15; border-left:3px solid var(--accent); padding:12px 14px; margin-bottom:20px;">
        <div style="font-family:'IBM Plex Mono',monospace; font-size:10px; text-transform:uppercase;
                    letter-spacing:0.15em; color:var(--accent); margin-bottom:8px;">Parser Limit</div>
        <div style="font-size:12px; color:var(--text); line-height:1.5;">
          This model builds <code style="color:var(--accent);">${unparseable.join(', ')}</code> dynamically
          (probably a <code style="color:var(--accent);">for</code> loop with <code style="color:var(--accent);">*args</code>).
          The parser can't statically read those layers, so they appear as empty containers
          and don't contribute to the parameter count.
        </div>
      </div>`;
  }

  if (hparamNames.length && inertHparams.length === hparamNames.length) {
    html += `
      <div class="sidebar-section" style="background:#1f2a1f; border-left:3px solid #5fd4a8; padding:12px 14px; margin-bottom:20px;">
        <div style="font-family:'IBM Plex Mono',monospace; font-size:10px; text-transform:uppercase;
                    letter-spacing:0.15em; color:#5fd4a8; margin-bottom:8px;">Fixed Architecture</div>
        <div style="font-size:12px; color:var(--text); line-height:1.5;">
          This model hard-codes its layer dimensions as literals. The constructor arguments
          (<code>${hparamNames.join(', ')}</code>) are stored but not used to size any layer,
          so the sliders below won't affect the diagram.
        </div>
      </div>`;
  } else if (inertHparams.length) {
    html += `
      <div class="sidebar-section" style="background:#1c1f26; border-left:3px solid #8a8f99; padding:10px 14px; margin-bottom:18px;">
        <div style="font-size:11px; color:var(--muted); line-height:1.5;">
          <code style="color:var(--muted);">${inertHparams.join(', ')}</code>
          ${inertHparams.length === 1 ? "doesn't" : "don't"} affect any visible layer dimension in this model.
        </div>
      </div>`;
  }

  if (state.selectedLayer) {
    const l = findLayerByPath(state.selectedLayer);
    if (l) {
      const rows = Object.entries(l.params || {})
        .filter(([k]) => !k.startsWith('_'))
        .map(([k, v]) => `<tr><td>${escapeHtml(k)}</td><td>${escapeHtml(String(v))}</td></tr>`)
        .join('');
      html += `
        <div class="sidebar-section">
          <h3>Selected Layer</h3>
          <div class="layer-detail">
            <div class="layer-name">${escapeHtml(l.name || l.layer_type)}</div>
            <div class="layer-type">${l.layer_type}</div>
            <div class="layer-desc">${escapeHtml(l.description || '')}</div>
            ${rows ? `<table class="param-table">${rows}</table>` : ''}
            ${l._computedParams ? `<div style="margin-top:10px;font-family:'IBM Plex Mono',monospace;font-size:11px;color:var(--muted);">≈ <span style="color:var(--accent);">${l._computedParams.toLocaleString()}</span> learnable parameters</div>` : ''}
          </div>
        </div>`;
    }
  }

  const numericArgs = Object.entries(m.init_args || {})
    .filter(([k, v]) => v !== null && !isNaN(parseInt(v)) && !k.startsWith('_'));

  if (numericArgs.length) {
    html += `<div class="sidebar-section"><h3>Hyperparameters</h3>`;
    numericArgs.forEach(([k, defStr]) => {
      const def = parseInt(defStr);
      const cur = state.hparams[k] !== undefined ? state.hparams[k] : def;
      let min = 1, max = Math.max(def * 4, 16);
      if (k.includes('dim') || k.includes('size') || k.includes('hidden') || k.includes('features')) {
        max = Math.max(2048, def * 4);
      } else if (k.includes('layers') || k.includes('heads') || k.includes('transformers')) {
        max = Math.max(16, def * 2);
      } else if (k.includes('dropout')) { min = 0; max = 1; }
      const d = cur - def;
      const cls = d > 0 ? 'up' : (d < 0 ? 'down' : '');
      const txt = d === 0 ? '' : (d > 0 ? `+${d}` : `${d}`);
      html += `
        <div class="hparam">
          <div class="hparam-label">
            <span class="hparam-name">${escapeHtml(k)}</span>
            <span>
              <span class="hparam-value">${cur}</span>
              <span class="hparam-delta ${cls}">${txt}</span>
            </span>
          </div>
          <input type="range" min="${min}" max="${max}" step="1" value="${cur}" data-hparam="${escapeHtml(k)}" />
        </div>`;
    });
    html += `</div>`;
  }

  if (m.docstring) {
    html += `
      <div class="sidebar-section">
        <h3>Description</h3>
        <p class="muted">${escapeHtml(m.docstring).split('\n').slice(0, 8).join('<br>')}</p>
      </div>`;
  }

  if (m.forward_steps && m.forward_steps.length) {
    html += `<div class="sidebar-section"><h3>Forward Pass</h3>`;
    m.forward_steps.slice(0, 12).forEach(step => {
      const used = state.selectedLayer && (step.uses || []).some(u =>
        state.selectedLayer === u || state.selectedLayer.startsWith(u + '/'));
      html += `<div class="forward-step ${used ? 'uses-selected' : ''}">${escapeHtml(step.code).slice(0, 200)}</div>`;
    });
    html += `</div>`;
  }

  sb.innerHTML = html;

  // LIVE slider wiring — every movement recomputes params
  sb.querySelectorAll('input[type=range]').forEach(input => {
    input.oninput = (e) => {
      const k = e.target.dataset.hparam;
      state.hparams[k] = parseInt(e.target.value);
      const vEl = e.target.closest('.hparam').querySelector('.hparam-value');
      if (vEl) vEl.textContent = e.target.value;
      recomputeAllParams(MODEL_DATA.layers || [], currentScope());
      renderSvg();
      renderStats();
    };
    input.onchange = () => render();
  });
}

function renderStats() {
  const scope = currentScope();
  const total = recomputeAllParams(MODEL_DATA.layers || [], scope);
  let n = 0;
  (function walk(ls) { ls.forEach(l => { n++; if (l.children) walk(l.children); }); })(MODEL_DATA.layers || []);
  const changed = total !== state.baselineParams;
  const delta = total - state.baselineParams;
  const pct = state.baselineParams ? ((delta / state.baselineParams) * 100).toFixed(1) : 0;
  document.getElementById('stats').innerHTML = `
    <div>FRAMEWORK<span class="stat-value">${MODEL_DATA.framework}</span></div>
    <div>LAYERS<span class="stat-value">${n}</span></div>
    <div>PARAMS<span class="stat-value ${changed ? 'total-changed' : ''}">${total.toLocaleString()}</span>
      ${changed ? `<span style="color:var(--muted);margin-left:8px;font-size:10px;">(${delta>0?'+':''}${delta.toLocaleString()}, ${delta>0?'+':''}${pct}%)</span>` : ''}
    </div>`;
}

// ============================================================
// Controls
// ============================================================

document.getElementById('btn-expand').onclick = () => {
  (function walk(ls, pre) {
    ls.forEach((l, i) => {
      const p = pre ? pre + '/' + i : (l.name || 'layer_' + i);
      if (CONTAINERS.has(l.layer_type)) state.expanded.add(p);
      if (l.children) walk(l.children, p);
    });
  })(MODEL_DATA.layers || [], '');
  render();
};
document.getElementById('btn-collapse').onclick = () => {
  state.expanded.clear(); state.selectedLayer = null; render();
};
document.getElementById('btn-fit').onclick = () => {
  const c = document.getElementById('canvas');
  const sx = (c.clientWidth - 40) / state.canvasWidth;
  const sy = (c.clientHeight - 40) / state.canvasHeight;
  // Allow up to 1.8x zoom so small models fill visible space instead of cowering in a corner
  state.zoom = Math.min(1.8, Math.min(sx, sy));
  applyZoom();
};
document.getElementById('zoom-in').onclick = () => { state.zoom = Math.min(2, state.zoom * 1.2); applyZoom(); };
document.getElementById('zoom-out').onclick = () => { state.zoom = Math.max(0.2, state.zoom / 1.2); applyZoom(); };
document.getElementById('zoom-reset').onclick = () => { state.zoom = 1; applyZoom(); };
function applyZoom() { document.getElementById('stage').style.transform = `scale(${state.zoom})`; }

document.getElementById('canvas').onclick = (e) => {
  if (e.target.id === 'canvas' || e.target.id === 'stage' || e.target.tagName === 'svg') {
    state.selectedLayer = null; render();
  }
};

// Boot
if (MODEL_DATA && MODEL_DATA.layers) {
  initHparams();
  render();
  setTimeout(() => document.getElementById('btn-fit').click(), 60);
} else {
  document.getElementById('svg-main').innerHTML = `
    <text x="50%" y="50%" text-anchor="middle" fill="#8a8f99" font-family="IBM Plex Mono" font-size="12">NO MODEL LOADED</text>`;
}
</script>
</body>
</html>
"""


def render_model(model_data: dict, height: int | None = None):
    """Render the model. Height is auto-computed from layer complexity if not given."""
    if height is None:
        # Shorter heights for small models (so the canvas doesn't look empty),
        # taller for rich ones with deep nesting.
        def count_deep(layers):
            t = 0
            for l in layers:
                t += 1
                t += count_deep(l.get('children') or [])
            return t
        n_deep = count_deep(model_data.get('layers', []))
        # Base 420px + ~14px per deep-layer, capped to a reasonable range.
        height = max(420, min(900, 420 + n_deep * 14))

    json_str = json.dumps(model_data, default=str)
    html = VISUALIZER_HTML.replace('__MODEL_JSON__', json_str)
    components.html(html, height=height, scrolling=False)
