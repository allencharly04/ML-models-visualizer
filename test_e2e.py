"""End-to-end smoke test: parse + visualizer pipeline."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'app'))

from parser.model_parser import parse_file
from app.visualizer import VISUALIZER_HTML

print("=" * 70)
print("End-to-end pipeline test")
print("=" * 70)

test_files = [
    'GRU.py',
    'XGBoost.py',
    'Ensemble_Transformer.py',
    'Bayesian_Autoencoder_99_with_timing.py',
]

for fname in test_files:
    fpath = Path('/mnt/user-data/uploads') / fname
    print(f"\n→ {fname}")
    result = parse_file(fpath)
    assert result['models'], f"No models extracted from {fname}!"

    for model in result['models'][:1]:   # just first model per file
        json_str = json.dumps(model, default=str)
        assert len(json_str) > 100, "model JSON suspiciously small"
        # Substitute into the HTML template (same as render_model does)
        html = VISUALIZER_HTML.replace('__MODEL_JSON__', json_str)
        # Validate: HTML contains the model name and key sections
        assert model['name'] in html
        assert 'sidebar-content' in html
        assert 'svg-main' in html
        # Validate JSON is round-trippable inside the HTML (no broken quotes etc.)
        # Find and re-parse the embedded JSON
        marker = 'const MODEL_DATA = '
        start = html.find(marker) + len(marker)
        end = html.find(';\n', start)
        embedded = html[start:end]
        re_parsed = json.loads(embedded)
        assert re_parsed['name'] == model['name']
        print(f"   ✓ {model['name']:30}  HTML={len(html):>6} bytes  layers={len(model['layers'])}  "
              f"hparams={sum(1 for v in (model.get('init_args') or {}).values() if v and str(v).lstrip('-').isdigit())}")

print("\n" + "=" * 70)
print("ALL TESTS PASSED")
print("=" * 70)
