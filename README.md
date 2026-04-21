# Agent 12 — Model Visualizer

> Drop in any Python file containing a PyTorch, Keras, or XGBoost model. Get an interactive architecture diagram inspired by [TensorFlow Playground](https://playground.tensorflow.org).

## What it does

- **Parses** `.py` files using AST (no code execution — safe).
- **Detects** PyTorch (`nn.Module`), Keras (`keras.Model`), and XGBoost wrappers.
- **Extracts** every layer, including children of `nn.Sequential` / `nn.ModuleList`.
- **Resolves** named dimensions (`hidden_dim`, `gru_output_dim`) against `__init__` defaults, then estimates parameter counts.
- **Renders** an interactive node graph: click any layer to see its parameters and description, expand containers to drill in, drag hyperparameter sliders.

Tested against 10 real models: GRU, Ensemble Transformer (3-stack), CNN with Attention Gates, WaveNet, Bayesian Autoencoder (Keras), XGBoost, custom-loss Transformer, and 3 variants of CNN/FFN ray predictors.

## Quickstart

```bash
# From your D:\allen\Agents\12. model visualizer\ folder
conda create -n agent12 python=3.11 -y
conda activate agent12
pip install streamlit

streamlit run app/main.py
```

Then upload any `.py` file containing a model class — or pick a sample from the dropdown if running from the same machine that has `/mnt/user-data/uploads/`.

## Project structure

```
agent12/
├── parser/
│   └── model_parser.py     # AST-based extraction. Returns ModelGraph dicts.
├── app/
│   ├── main.py             # Streamlit shell: file upload, sample picker, tabs for multi-model files
│   └── visualizer.py       # Self-contained HTML/JS visualizer embedded via st.components
├── test_parser.py          # Sanity check across all 10 sample models
└── test_e2e.py             # End-to-end pipeline test (parse → render → validate HTML)
```

## How the parser works

1. **Framework detection** — regex on imports (`import torch`, `import xgboost`, etc.).
2. **Class discovery** — walks the AST to find classes inheriting from `nn.Module`, `keras.Model`, or wrapping `xgb.XGB...`.
3. **Layer extraction** — for each class, scans `__init__` for `self.something = nn.X(...)` assignments. Recurses into `Sequential`/`ModuleList` containers (including list comprehensions).
4. **Scope resolution** — builds a name→value scope from `__init__` arguments and `self.x = expr` assignments, then evaluates layer args (e.g. `nn.Linear(hidden_dim, 512)`) against that scope to compute parameter counts.
5. **Forward pass** — extracts dataflow from `forward()` / `call()`: which `self.layer` is called in what order.
6. **Output** — a JSON `ModelGraph` per detected class, ready for the visualizer.

## How the visualizer works

Single-page HTML/JS embedded into Streamlit via `streamlit.components.v1`. No build step, no React Flow dependency — just vanilla JS doing layout, SVG edges, and DOM nodes.

- **Layout**: tree-walking pass that places top-level layers in a vertical column. Containers expand horizontally to show children (which themselves can be containers — recursive).
- **Interactivity**: click a layer to select it (sidebar shows full details). Click a container's `+` to expand it. Sliders update hyperparameter values; releasing the slider triggers a full re-render with new parameter counts.
- **Visual identity**: dark editorial — Source Serif 4 for the title, IBM Plex Mono for code/labels, single accent color (`#ff6b35`), color-coded layer types.

## Verified to work on these files

| File | Framework | Models | Layers | Resolved params |
|------|-----------|--------|--------|----------------:|
| Pytorch_FFNN_with_timing.py | pytorch | 1 | 1 | 0* |
| GRU.py | pytorch | 1 | 7 (31 nested) | 295,552 |
| CNN_with_Attention_Gates.py | pytorch | 6 | 27 | 103,950 |
| Wavenet.py | pytorch | 2 | 9 | 34,049 |
| Auto_Encoder.py | pytorch | 1 | 10 | 0* |
| Ensemble_Transformer.py | pytorch | 3 | 14 (45 nested) | 398,592 |
| Transformer_custom_loss.py | pytorch | 5 | 17 | 790,048 |
| CNN_Spatial_Ray_Predictor_alternate.py | pytorch | 3 | 5 | 51,460 |
| Bayesian_Autoencoder_99_with_timing.py | keras | 1 | 4 | 0* |
| XGBoost.py | xgboost | 1 | 0** | n/a |

\* Files where layer dimensions are passed in at instantiation rather than as `__init__` defaults — the slider-based recompute will fill these in once you set values.
\*\* XGBoost models don't have layers in the neural-net sense; v2 will render the tree ensemble structure.

## Roadmap

**v1 (this build)** — done:
- AST parser, scope resolution, parameter counting
- Interactive node graph with container drilling
- Hyperparameter sliders with live param-count recompute
- Plain-language layer descriptions for ~40 layer types
- Forward-pass dataflow listing
- Multi-model file support via tabs

**v2** — next likely additions:
- Tree visualization for XGBoost (per-output-dim ensembles, per-tree drill-down, feature importance bars)
- LLM-generated explanations per layer using your existing Groq/Ollama setup — feed the layer + parent context, get a paragraph explaining what it does *in this model*
- Export the model graph as PNG/SVG for documentation
- Functional-API support (PyTorch models defined via `nn.Sequential` at module level rather than as classes)

**v3** — ambitious:
- Toy-mode retraining: auto-shrink the model and train it on a 2D synthetic dataset, Playground-style, with live loss curves
- Attention head visualization for transformers
- Side-by-side architecture comparison (e.g. your 6 thesis models)

## Known limitations

- **Custom Python tricks**: models built via metaclasses, decorators, or fully dynamic `nn.Module` construction won't parse cleanly — fallback to executing the file in a sandbox would help here but isn't built yet.
- **Dimensions not in scope**: when a layer uses `output_dim` and `output_dim` is a positional `__init__` arg with no default, the param count shows 0. The slider workflow fixes this for v2.
- **Functional-API Keras models** (`Model(inputs, outputs)` style) aren't yet detected — only the `class X(keras.Model)` subclassing pattern is.

## Deploy

Once you're happy with it locally, push to `allencharly04/agent12-model-visualizer` and deploy on Streamlit Cloud — same workflow as your stock dashboard. The whole thing is single-file Streamlit + one Python parser, so no special infra needed.
