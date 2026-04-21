"""Quick test of the parser against all uploaded files."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'parser'))
from model_parser import parse_file

UPLOADS = Path('/mnt/user-data/uploads')

print(f"{'File':<48} {'Framework':<10} {'Models':<8} {'Layers':<8} {'Params':<12}")
print("-" * 100)

for f in sorted(UPLOADS.glob('*.py')):
    result = parse_file(f)
    n_models = len(result['models'])
    n_layers = sum(len(m['layers']) for m in result['models'])

    def count_params(layers):
        total = 0
        for l in layers:
            total += l.get('estimated_params', 0)
            total += count_params(l.get('children', []))
        return total

    total_params = sum(count_params(m['layers']) for m in result['models'])
    fw = result['framework']
    print(f"{f.name:<48} {fw:<10} {n_models:<8} {n_layers:<8} {total_params:>12,}")

    if result['errors']:
        for e in result['errors']:
            print(f"    ⚠ {e}")
    for m in result['models']:
        print(f"    └─ {m['name']:<35} layers={len(m['layers'])}  forward_steps={len(m['forward_steps'])}")
