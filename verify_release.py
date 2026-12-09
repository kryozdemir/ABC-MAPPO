from pathlib import Path
import hashlib, json, tokenize, io, ast
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parent
for name, entry in json.loads((root/'source_provenance.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==entry['release_sha256'], name
for path in root.rglob('*.py'):
    if '.venv' in path.parts or 'runs' in path.parts: continue
    text=path.read_text(); ast.parse(text)
    assert not any(t.type==tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(text).readline)), path
base=root/'results'/'main'
x=pd.read_csv(base/'ABC_MAPPO_main_final_seedwise.csv')
assert len(x)==420 and not x.duplicated(['scenario','seed','method']).any()
assert x.groupby(['scenario','method']).size().eq(10).all()
assert x.ppo_steps.eq(500000).all() and x.source_steps.eq(0).all() and x.search_steps.eq(0).all()
assert x.n.eq(500).all() and np.allclose(x.win_rate,x.wins/x.n)
v=pd.read_csv(base/'ABC_MAPPO_validation_curves.csv')
assert len(v)==4200 and not v.duplicated(['scenario','seed','method','steps']).any()
assert v.groupby(['scenario','seed','method']).size().eq(10).all()
assert v.n.eq(100).all() and np.allclose(v.win_rate,v.wins/v.n)
for name,n in [('learning_auc',420),('mechanism_seedwise',160),('mechanism_training_windows',800),('statistical_comparisons',72),('stability_bootstrap',36)]:
    assert len(pd.read_csv(base/f'ABC_MAPPO_{name}.csv'))==n
print('PASS_RELEASE_SOURCE_AND_RESULTS')
