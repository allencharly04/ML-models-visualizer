"""
Model Parser - The brain of Agent 12.

Reads a .py file containing ML model definitions and extracts a structured
representation of the architecture that the visualizer can render.

Strategy: AST-based static analysis (no execution = safe).
We walk the syntax tree to find class definitions inheriting from nn.Module,
keras.Model, or wrapper patterns (XGBoost), then extract layers from __init__
and dataflow from forward().
"""

import ast
import re
from dataclasses import dataclass, field, asdict
from typing import Optional, Any
from pathlib import Path


# ---------------------------------------------------------------------------
# Data classes — the schema the visualizer consumes
# ---------------------------------------------------------------------------

@dataclass
class Layer:
    """A single layer or sub-module in a model."""
    name: str                          # attribute name, e.g. 'self.gru' -> 'gru'
    layer_type: str                    # 'Linear', 'GRU', 'Sequential', etc.
    params: dict = field(default_factory=dict)   # constructor kwargs
    children: list = field(default_factory=list) # for Sequential / ModuleList
    description: str = ""              # plain-english, for tooltips
    estimated_params: int = 0          # learnable parameters (best-effort)


@dataclass
class ModelGraph:
    """The full extracted model."""
    name: str
    framework: str                     # 'pytorch' | 'keras' | 'xgboost' | 'sklearn'
    docstring: str = ""
    init_args: dict = field(default_factory=dict)  # __init__ argument defaults (from sig)
    resolved_scope: dict = field(default_factory=dict)  # FULL scope: init_args + self.x = <expr>
    layers: list = field(default_factory=list)
    sub_models: list = field(default_factory=list) # nested model classes
    forward_steps: list = field(default_factory=list)  # high-level dataflow
    raw_source: str = ""

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Framework detection — first line of triage
# ---------------------------------------------------------------------------

def detect_framework(source: str) -> str:
    """Best-effort framework identification from imports and usage."""
    has_torch = bool(re.search(r'\bimport\s+torch\b|\bfrom\s+torch\b', source))
    has_keras = bool(re.search(r'\bimport\s+keras\b|\bfrom\s+keras\b|tf\.keras', source))
    has_tf    = bool(re.search(r'\bimport\s+tensorflow\b', source))
    has_xgb   = bool(re.search(r'\bimport\s+xgboost\b|\bxgb\.XGB', source))
    has_sk    = bool(re.search(r'\bfrom\s+sklearn\b', source))

    # Order matters — XGBoost code often imports torch for CUDA checks
    if has_xgb:    return 'xgboost'
    if has_keras or has_tf: return 'keras'
    if has_torch:  return 'pytorch'
    if has_sk:     return 'sklearn'
    return 'unknown'


# ---------------------------------------------------------------------------
# AST helpers — turn ast nodes into readable strings & numbers
# ---------------------------------------------------------------------------

def _unparse(node) -> str:
    """Best-effort source recovery from an AST node."""
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _kwargs_from_call(call: ast.Call) -> dict:
    """Extract keyword arguments from a Call node, preserving positional too."""
    out = {}
    # Positional args -> arg0, arg1, ...
    for i, a in enumerate(call.args):
        out[f'_arg{i}'] = _unparse(a)
    # Keyword args
    for kw in call.keywords:
        if kw.arg is None:    # **kwargs
            out['__kwargs__'] = _unparse(kw.value)
        else:
            out[kw.arg] = _unparse(kw.value)
    return out


def _call_target(call: ast.Call) -> str:
    """Get the dotted name being called, e.g. 'nn.Linear' or 'xgb.XGBRegressor'."""
    return _unparse(call.func)


def _short_type(target: str) -> str:
    """'nn.Sequential' -> 'Sequential', 'torch.nn.Linear' -> 'Linear'."""
    return target.rsplit('.', 1)[-1] if '.' in target else target


# ---------------------------------------------------------------------------
# Layer descriptions — human explanations keyed off layer type
# ---------------------------------------------------------------------------

LAYER_DESCRIPTIONS = {
    # Linear & basic
    'Linear':      "Fully-connected layer. Multiplies input by a weight matrix and adds a bias.",
    'Dense':       "Fully-connected layer (Keras). Applies y = activation(Wx + b).",
    'Bilinear':    "Bilinear transformation between two inputs.",
    # Convolutions
    'Conv1d':      "1D convolution. Slides a kernel along one axis — common for sequences/audio.",
    'Conv2d':      "2D convolution. Slides a kernel across height & width — the workhorse of image models.",
    'Conv3d':      "3D convolution. Spatiotemporal — used for video.",
    'ConvTranspose2d': "Transposed (fractionally-strided) convolution. Upsamples feature maps.",
    # Recurrent
    'GRU':         "Gated Recurrent Unit. Sequence model with reset & update gates — lighter than LSTM.",
    'LSTM':        "Long Short-Term Memory. Sequence model with input/forget/output gates — handles long-range dependencies.",
    'RNN':         "Vanilla recurrent layer. Simple but suffers from vanishing gradients.",
    # Attention / Transformer
    'MultiheadAttention': "Multi-head self-attention. Each head learns a different 'view' of how tokens relate.",
    'TransformerEncoder': "Stack of transformer encoder layers — self-attention + feed-forward.",
    'TransformerDecoder': "Stack of transformer decoder layers — masked self-attention + cross-attention.",
    'TransformerEncoderLayer': "A single transformer block: attention → feed-forward, with residuals & norms.",
    # Normalisation
    'BatchNorm1d': "Batch normalization. Re-centers & rescales activations across the batch dim.",
    'BatchNorm2d': "Batch normalization for 2D feature maps.",
    'LayerNorm':   "Layer normalization. Normalizes across features per-sample — standard in transformers.",
    'GroupNorm':   "Group normalization. Compromise between batch and layer norm.",
    'InstanceNorm2d': "Instance normalization. Per-sample, per-channel.",
    # Pooling
    'MaxPool2d':   "Max pooling. Down-samples by taking the max in each window.",
    'AvgPool2d':   "Average pooling. Down-samples by averaging each window.",
    'AdaptiveAvgPool1d': "Adaptive average pool — outputs a fixed size regardless of input length.",
    'AdaptiveAvgPool2d': "Adaptive average pool to a target spatial size — common before classification heads.",
    'Flatten':     "Flattens spatial dims into a single feature vector.",
    # Activations
    'ReLU':        "Rectified Linear Unit. f(x) = max(0, x). The default nonlinearity.",
    'GELU':        "Gaussian Error Linear Unit. Smoother than ReLU — standard in transformers.",
    'LeakyReLU':   "ReLU that allows a small negative slope, preventing dead neurons.",
    'Tanh':        "Hyperbolic tangent. Squashes to (-1, 1).",
    'Sigmoid':     "Sigmoid. Squashes to (0, 1) — used for binary outputs & gates.",
    'Softmax':     "Softmax. Turns logits into a probability distribution.",
    'SiLU':        "Sigmoid Linear Unit (Swish). x * sigmoid(x).",
    # Regularisation
    'Dropout':     "Randomly zeros activations during training — combats overfitting.",
    'Dropout2d':   "Channel-wise dropout for 2D feature maps.",
    # Containers
    'Sequential':  "A pipeline that runs its child layers in order.",
    'ModuleList':  "A list of sub-modules — you control the order in forward().",
    'ModuleDict':  "A dict of sub-modules — keyed access in forward().",
    # Embeddings
    'Embedding':   "Lookup table mapping integer IDs to dense vectors.",
    # XGBoost
    'XGBRegressor':  "Gradient-boosted regression trees. Builds trees sequentially, each correcting the prior's errors.",
    'XGBClassifier': "Gradient-boosted classification trees.",
}


def describe_layer(layer_type: str, params: dict) -> str:
    """Return a friendly description, optionally enriched with key params."""
    base = LAYER_DESCRIPTIONS.get(layer_type, f"{layer_type} layer.")
    extras = []
    if 'in_features' in params and 'out_features' in params:
        extras.append(f"{params['in_features']} → {params['out_features']}")
    elif '_arg0' in params and '_arg1' in params and layer_type in ('Linear', 'Dense'):
        extras.append(f"{params['_arg0']} → {params['_arg1']}")
    if 'num_heads' in params:
        extras.append(f"{params['num_heads']} heads")
    if 'num_layers' in params:
        extras.append(f"{params['num_layers']} layers")
    if 'dropout' in params:
        extras.append(f"dropout={params['dropout']}")
    return base + (f"  ({', '.join(extras)})" if extras else "")


# ---------------------------------------------------------------------------
# Parameter counting (rough estimates from string-form args)
# ---------------------------------------------------------------------------

def _try_int(s: str, scope: dict | None = None) -> Optional[int]:
    """Attempt to evaluate a stringified arg to an int.

    `scope` is an optional name->value dict for resolving variables like
    `hidden_dim` against __init__ defaults.
    """
    if s is None:
        return None
    try:
        node = ast.parse(str(s), mode='eval').body
        return _eval_int_node(node, scope or {})
    except Exception:
        return None


def _eval_int_node(node, scope: dict) -> Optional[int]:
    """Recursive integer evaluator over a tiny safe subset of expressions."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_int_node(node.operand, scope)
        return -v if v is not None else None
    if isinstance(node, ast.Name):
        # Resolve via scope; recursively evaluate the default expr
        if node.id in scope:
            v = scope[node.id]
            if isinstance(v, int): return v
            if isinstance(v, str):
                return _try_int(v, scope)
        return None
    if isinstance(node, ast.Attribute):
        # Things like self.hidden_dim or self.input_dim
        # Drop the receiver and look up the attribute name in scope
        if node.attr in scope:
            v = scope[node.attr]
            if isinstance(v, int): return v
            if isinstance(v, str): return _try_int(v, scope)
        return None
    if isinstance(node, ast.BinOp):
        left  = _eval_int_node(node.left, scope)
        right = _eval_int_node(node.right, scope)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):     return left * right
        if isinstance(node.op, ast.Add):      return left + right
        if isinstance(node.op, ast.Sub):      return left - right
        if isinstance(node.op, ast.FloorDiv): return left // right
        if isinstance(node.op, ast.Div) and right != 0: return left // right
    if isinstance(node, ast.IfExp):
        # `hidden_dim * 2 if bidirectional else hidden_dim`
        # Try the body branch first (the common assumption), fall back to else
        v = _eval_int_node(node.body, scope)
        if v is not None: return v
        return _eval_int_node(node.orelse, scope)
    return None


def estimate_params(layer_type: str, params: dict, scope: dict | None = None) -> int:
    """Rough learnable-parameter count. Returns 0 if unknown."""
    scope = scope or {}
    def g(*keys, default=None):
        for k in keys:
            if k in params:
                v = _try_int(str(params[k]), scope)
                if v is not None: return v
        return default

    if layer_type == 'Linear':
        in_f  = g('in_features', '_arg0')
        out_f = g('out_features', '_arg1')
        if in_f and out_f: return in_f * out_f + out_f
    elif layer_type in ('Conv1d', 'Conv2d'):
        in_c  = g('in_channels', '_arg0')
        out_c = g('out_channels', '_arg1')
        k     = g('kernel_size', '_arg2', default=3)
        if in_c and out_c:
            kk = k * k if layer_type == 'Conv2d' else k
            return in_c * out_c * kk + out_c
    elif layer_type in ('GRU', 'LSTM'):
        in_s  = g('input_size', '_arg0')
        h_s   = g('hidden_size', '_arg1')
        n_l   = g('num_layers', default=1)
        bidir = 'bidirectional=True' in str(params.get('bidirectional', ''))
        gate_mult = 4 if layer_type == 'LSTM' else 3
        if in_s and h_s:
            d = 2 if bidir else 1
            single = gate_mult * (in_s * h_s + h_s * h_s + 2 * h_s)
            return single * n_l * d
    elif layer_type == 'Embedding':
        n  = g('num_embeddings', '_arg0')
        d  = g('embedding_dim', '_arg1')
        if n and d: return n * d
    elif layer_type == 'LayerNorm':
        n = g('normalized_shape', '_arg0')
        if n: return 2 * n
    elif layer_type in ('BatchNorm1d', 'BatchNorm2d'):
        n = g('num_features', '_arg0')
        if n: return 2 * n
    return 0


# ---------------------------------------------------------------------------
# Class extraction — find model classes & their layers
# ---------------------------------------------------------------------------

PYTORCH_BASES = {'nn.Module', 'Module', 'torch.nn.Module'}
KERAS_BASES   = {'keras.Model', 'tf.keras.Model', 'Model', 'keras.layers.Layer'}


def _is_model_class(node: ast.ClassDef) -> Optional[str]:
    """Returns 'pytorch'/'keras' if class is a model, else None."""
    for base in node.bases:
        b = _unparse(base)
        if b in PYTORCH_BASES: return 'pytorch'
        if b in KERAS_BASES:   return 'keras'
    return None


def _is_xgboost_wrapper(node: ast.ClassDef, source: str) -> bool:
    """Detect classes that wrap XGBoost (no nn.Module base, but uses xgb.XGB...)."""
    class_src = ast.get_source_segment(source, node) or ""
    return bool(re.search(r'xgb\.XGB(Regressor|Classifier)', class_src))


def _extract_init_defaults(init_fn: ast.FunctionDef) -> dict:
    """Pull default values from __init__ signature."""
    defaults = {}
    args = init_fn.args.args[1:]   # skip self
    n_defaults = len(init_fn.args.defaults)
    n_no_default = len(args) - n_defaults
    for i, arg in enumerate(args):
        if i >= n_no_default:
            defaults[arg.arg] = _unparse(init_fn.args.defaults[i - n_no_default])
        else:
            defaults[arg.arg] = None
    return defaults


def _walk_layer_call(call: ast.Call, name: str = "", scope: dict | None = None) -> Layer:
    """Convert an `nn.Linear(...)` style Call into a Layer object, recursively."""
    scope = scope or {}
    target = _call_target(call)
    layer_type = _short_type(target)
    params = _kwargs_from_call(call)
    layer = Layer(name=name or layer_type.lower(),
                  layer_type=layer_type,
                  params=params)

    # Containers - recurse into positional args
    if layer_type in ('Sequential', 'ModuleList', 'ModuleDict'):
        for i, a in enumerate(call.args):
            if isinstance(a, ast.Call):
                layer.children.append(_walk_layer_call(a, f"{name}.{i}", scope))
            elif isinstance(a, ast.ListComp) or isinstance(a, ast.List):
                for j, elt in enumerate(getattr(a, 'elts', [])):
                    if isinstance(elt, ast.Call):
                        layer.children.append(_walk_layer_call(elt, f"{name}.{j}", scope))
                if isinstance(a, ast.ListComp) and isinstance(a.elt, ast.Call):
                    repeat_layer = _walk_layer_call(a.elt, f"{name}.element", scope)
                    repeat_layer.params['_repeated'] = True
                    layer.children.append(repeat_layer)

    layer.description = describe_layer(layer_type, params)
    layer.estimated_params = estimate_params(layer_type, params, scope)
    return layer


def _build_init_scope(init_fn: ast.FunctionDef, defaults: dict) -> dict:
    """Build a name->value scope from __init__ for resolving named dimensions."""
    scope = dict(defaults)
    for stmt in ast.walk(init_fn):
        if not isinstance(stmt, ast.Assign):
            continue
        for tgt in stmt.targets:
            if (isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == 'self'
                and not isinstance(stmt.value, ast.Call)):
                rhs = _unparse(stmt.value)
                # Skip self-referential assignments like `self.input_dim = input_dim`
                # that would clobber a useful constructor default with a name-lookup
                # (which then loops on itself). Only overwrite if the RHS is NOT
                # just the same bare name, OR if the current scope value is None.
                if rhs.strip() == tgt.attr and scope.get(tgt.attr) is not None:
                    continue
                scope[tgt.attr] = rhs
    return scope


def _extract_layers_from_init(init_fn: ast.FunctionDef, scope: dict) -> list:
    """Walk __init__ body and pull out `self.something = nn.X(...)` assignments."""
    layers = []
    for stmt in ast.walk(init_fn):
        if not isinstance(stmt, ast.Assign):
            continue
        for tgt in stmt.targets:
            if (isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == 'self'
                and isinstance(stmt.value, ast.Call)):
                layer = _walk_layer_call(stmt.value, name=tgt.attr, scope=scope)
                layers.append(layer)
    return layers


def _extract_forward_steps(cls: ast.ClassDef) -> list:
    """High-level summary of forward() — what calls what, in order."""
    forward_fn = next((b for b in cls.body
                       if isinstance(b, ast.FunctionDef)
                       and b.name in ('forward', 'call')), None)
    if not forward_fn:
        return []

    steps = []
    for stmt in forward_fn.body:
        # Comments / docstrings — skip
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue

        src = _unparse(stmt).strip()
        if not src or src.startswith('#'):
            continue

        # Detect calls to self.<layer>(...)
        used_layers = []
        for sub in ast.walk(stmt):
            if (isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == 'self'):
                used_layers.append(sub.func.attr)

        if used_layers or len(src) < 120:
            steps.append({'code': src, 'uses': used_layers})

    return steps[:30]   # cap for readability


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_file(path: str | Path) -> dict:
    """
    Parse a .py file and return a dict with all detected models.

    Returns:
        {
            'file': str,
            'framework': str,
            'models': [ModelGraph as dict, ...],
            'errors': [str, ...]
        }
    """
    path = Path(path)
    source = path.read_text(encoding='utf-8', errors='replace')
    framework = detect_framework(source)

    result = {
        'file': str(path.name),
        'framework': framework,
        'models': [],
        'errors': [],
    }

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        result['errors'].append(f"Syntax error: {e}")
        return result

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue

        kind = _is_model_class(node)
        is_xgb = (framework == 'xgboost' and _is_xgboost_wrapper(node, source))

        if not kind and not is_xgb:
            continue

        graph = ModelGraph(
            name=node.name,
            framework=kind or 'xgboost',
            docstring=ast.get_docstring(node) or "",
            raw_source=ast.get_source_segment(source, node) or "",
        )

        # Find __init__ for layer extraction
        init_fn = next((b for b in node.body
                        if isinstance(b, ast.FunctionDef) and b.name == '__init__'), None)
        if init_fn:
            graph.init_args = _extract_init_defaults(init_fn)
            scope = _build_init_scope(init_fn, graph.init_args)
            # Drop None entries (args without defaults) — they add no info and
            # can't be resolved downstream.
            graph.resolved_scope = {k: v for k, v in scope.items() if v is not None}
            graph.layers = _extract_layers_from_init(init_fn, scope)

        graph.forward_steps = _extract_forward_steps(node)
        result['models'].append(graph.to_dict())

    if not result['models']:
        result['errors'].append("No model classes detected. The file may use functional APIs or unusual patterns.")

    return result


# ---------------------------------------------------------------------------
# CLI for quick testing
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys, json
    if len(sys.argv) < 2:
        print("Usage: python model_parser.py <file.py>")
        sys.exit(1)
    out = parse_file(sys.argv[1])
    print(json.dumps(out, indent=2, default=str))
