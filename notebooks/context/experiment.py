from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

inputs = Path('/kaggle/input')
train_path, = inputs.rglob('train.csv')
audit_path, = inputs.rglob('e11b_oof_rows.parquet')
configs = [p for p in inputs.rglob('config.json')]
model_path, = configs
train = pd.read_csv(train_path).set_index('id')
audit = pd.read_parquet(audit_path)
folds = audit.groupby('prompt_id').fold
assert folds.nunique().eq(1).all()
train['fold'] = train.prompt_id.map(folds.first())
assert train.fold.notna().all()
labels = sorted(train.model.unique())
tokenizer = AutoTokenizer.from_pretrained(model_path.parent, local_files_only=True)
tokenizer.padding_side = 'right'
model = AutoModel.from_pretrained(
    model_path.parent, local_files_only=True, torch_dtype=torch.float16,
    device_map={"": 0},
).eval()
layers = len(model.layers)
features = []
with torch.inference_mode():
    for i in range(0, len(train), 8):
        batch = tokenizer(
            train.text.iloc[i:i+8].tolist(), padding=True, truncation=True,
            max_length=384, return_tensors='pt',
        ).to('cuda')
        out = model(**batch, output_hidden_states=True, use_cache=False)
        mask = batch.attention_mask.unsqueeze(-1)
        pooled = []
        for layer in (layers//4, layers//2, layers*3//4, layers):
            states = out.hidden_states[layer].float()
            mean = (states * mask).sum(dim=1) / mask.sum(dim=1)
            rms = ((states.square() * mask).sum(dim=1) / mask.sum(dim=1)).sqrt()
            pooled.extend((mean, rms))
        features.append(torch.cat(pooled, dim=1).cpu().numpy())
        if i % 256 == 0:
            print('Embedded passages', i, flush=True)
features = np.concatenate(features)
np.save('context_features.npy', features.astype(np.float16))

groups = {
    'flash': [s for s in labels if s.startswith('gemini-') and s.endswith('-flash')],
    'gpt': [s for s in labels if s.startswith('gpt-5.6-')],
    'fable_glm': [s for s in labels if s.startswith(('claude-fable-', 'glm-'))],
}
audit_rows = train.index.get_indexer(audit.id)
assert (audit_rows >= 0).all()
y = pd.Index(labels).get_indexer(audit.true_model)
base = audit[['logp__'+s for s in labels]].to_numpy(float)
baseline = base.argmax(1)

def balanced(correct, mask):
    return audit.loc[mask].assign(correct=correct[mask]).groupby(
        ['regime', 'true_model']).correct.mean().mean()

results = []
predictions = train[['model', 'fold']].copy()
for name, group in groups.items():
    group_indices = pd.Index(labels).get_indexer(group)
    scores = np.empty((len(train), len(group)))
    for fold in sorted(train.fold.unique()):
        test = train.fold.eq(fold)
        fit = ~test & train.model.isin(group)
        head = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=400))
        head.fit(features[fit], train.model[fit])
        assert list(head.classes_) == group
        scores[test] = head.predict_log_proba(features[test])
    for j, label in enumerate(group):
        predictions[label] = scores[:, j]
    candidates = np.isin(baseline, group_indices)
    local_base = base[:, group_indices]
    for strength in (0, 0.05, 0.1, 0.2, 0.4, 0.8):
        choices = group_indices[(local_base + strength * scores[audit_rows]).argmax(1)]
        selected = np.where(candidates, choices, baseline)
        for fold in sorted(audit.fold.unique()):
            mask = audit.fold.eq(fold).to_numpy()
            before = baseline == y
            after = selected == y
            results.append(dict(group=name, strength=strength, fold=fold,
                gain=balanced(after, mask)-balanced(before, mask),
                fixes=int((mask & ~before & after).sum()),
                regressions=int((mask & before & ~after).sum())))
predictions.to_csv('context_oof.csv')
table = pd.DataFrame(results)
table.to_csv('context_results.csv', index=False)
print(table.groupby(['group', 'strength'])[['gain','fixes','regressions']].agg(
    {'gain':'mean','fixes':'sum','regressions':'sum'}).to_string(), flush=True)
