%%writefile cl5_infer_worker.py
# one process = one GPU: runs its models one after another and writes, per model, the log-probs of every fold.
# The frozen lower part (layers 0..START-1) is computed ONCE per passage; the five fold tops (layers START..END-1 + final norm + head) run on its output.
# argv: cfg.json  gpu_index  code1,code2,...
import os, sys, json, time, gc, math
import numpy as np, torch, torch.nn.functional as F
C = json.load(open(sys.argv[1])); GPU = int(sys.argv[2]); CODES = sys.argv[3].split(',')
sys.path.insert(0, C['HERE']); import cl1_load as CL
T0 = time.time()
def log(*a): print('[gpu%d %.1f min]' % (GPU, (time.time() - T0) / 60), *a, flush=True)
if C['CPU']: DEV = torch.device('cpu')
else:
    torch.cuda.set_device(GPU); DEV = torch.device('cuda', GPU)
AMP = (not C['CPU']) and C['AMP']
def amp(): return torch.autocast('cuda', dtype=torch.float16, enabled=AMP) if not C['CPU'] else torch.autocast('cpu', enabled=False)

class Stop(Exception): pass

def run_model(code):
    M = C['MODELS'][code]; START, END, D, PAD, NC = M['START'], M['END'], M['D'], M['PAD'], M['NC']
    import shutil
    BASE = os.path.join(C['WORK'], 'base_' + code)                 # sequential copy to the local disk (mounted dataset + mmap = very slow)
    if not os.path.exists(BASE + '/.done'):
        t_ = time.time(); shutil.rmtree(BASE, ignore_errors=True); os.makedirs(BASE)
        for f_ in sorted(os.listdir(M['BASE'])):
            if os.path.isfile(os.path.join(M['BASE'], f_)): shutil.copyfile(os.path.join(M['BASE'], f_), os.path.join(BASE, f_))
        open(BASE + '/.done', 'w').write('ok'); log('%s base copied to the local disk in %.1f min' % (code, (time.time() - t_) / 60))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    model = CL.load_base(BASE, END, dtype=torch.bfloat16 if not C['CPU'] else torch.float32)
    model = model.to(DEV).float().eval()
    for p in model.parameters(): p.requires_grad_(False)
    shutil.rmtree(BASE, ignore_errors=True)                         # the model is on the GPU: free the disk for the stack
    L = CL.layer_list(model, END); mods = CL.trained_modules(model, START, END)
    norm = CL.final_norm(model)
    types = [getattr(L[j], 'attention_type', None) for j in range(START, END)]
    if len(set(types)) > 1: raise RuntimeError('%s: the top layers have different attention types %s (the cached mask is for one type)' % (code, types))
    # fold weights in RAM (fp16 as saved); heads on the device
    SD, HEAD = {}, {}
    for f, ck in M['FOLD_CKPTS'].items():
        sd = torch.load(ck, map_location='cpu')
        SD[f] = [{k[len('layer%d.' % i):]: v for k, v in sd.items() if k.startswith('layer%d.' % i)} for i in range(len(mods))]
        h = CL.Head(D, NC); h.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('head.')}); HEAD[f] = h.to(DEV).float().eval()
        n_extra = len([k for k in sd if not k.startswith('head.') and int(k.split('.')[0][5:]) >= len(mods)])
        if n_extra: raise RuntimeError('%s %s: %d weights for modules that do not exist here' % (code, f, n_extra))
    def load_fold(f):
        for m_, s_ in zip(mods, SD[f]): m_.load_state_dict(s_, strict=True)
    cap = {'on': True}
    def pre(mod, args, kwargs):
        if not cap['on']: return None
        kw = dict(kwargs)
        h = args[0] if args else kw.pop('hidden_states')
        cap['h'] = h; cap['args'] = tuple(args[1:]); cap['kw'] = kw
        raise Stop
    hook = L[START].register_forward_pre_hook(pre, with_kwargs=True)
    def lower(ids, am):
        cap['on'] = True
        try:
            with torch.no_grad(), amp(): model(input_ids=ids, attention_mask=am, use_cache=False)
        except Stop: pass
        else: raise RuntimeError('the hook on layer %d did not fire' % START)
        return cap['h'], cap['args'], cap['kw']
    def top(h, args, kw, f, am):
        cap['on'] = False                                       # the hook sits on layer START: off while the top runs
        with torch.no_grad():
            with amp():
                for j in range(START, END):
                    o = L[j](h, *args, **kw); h = o[0] if isinstance(o, (tuple, list)) else o
                if norm is not None: h = norm(h)
            m = am.unsqueeze(-1).float(); x = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)   # the pooled vector the head sees
            return HEAD[f](x).float().log_softmax(-1), x
    cur = {'f': None}
    def use_fold(f):
        if cur['f'] != f: load_fold(f); cur['f'] = f

    out = {}
    for job, J in C['JOBS'].items():                          # 'test' (all folds per passage) and 'train' (its own held-out fold)
        texts = J['texts']; folds = J['folds']                # folds[i] = the folds to apply to passage i
        ids = tok(texts, truncation=True, max_length=M['MAXTOK'], add_special_tokens=True)['input_ids']
        ids = [x if len(x) else [PAD] for x in ids]
        LEN = np.array([len(x) for x in ids])
        G = np.full((len(C['FOLDS']), len(texts), NC), np.nan, np.float32)
        Fx = np.zeros((len(C['FOLDS']), len(texts), D), np.float16) if C.get('FEATS') else None
        keys = {}
        for j in range(len(texts)): keys.setdefault(tuple(folds[j]), []).append(j)     # passages with the same folds run together
        t1 = time.time(); done = 0; first = True
        for key, idxs in keys.items():
            idxs = np.array(idxs); order = idxs[np.argsort(-LEN[idxs], kind='stable')]
            for c0 in range(0, len(order), C['CHUNK']):
                chunk = order[c0:c0 + C['CHUNK']]; cache = []
                for b0 in range(0, len(chunk), C['BS']):
                    b = chunk[b0:b0 + C['BS']]; Lb = int(LEN[b].max())
                    x = np.full((len(b), Lb), PAD, np.int64); a = np.zeros((len(b), Lb), np.int64)
                    for r, j in enumerate(b): x[r, :LEN[j]] = ids[j]; a[r, :LEN[j]] = 1
                    x = torch.from_numpy(x).to(DEV); a = torch.from_numpy(a).to(DEV)
                    h, args, kw = lower(x, a); cache.append((b, x, a, h, args, kw))
                for f in key:
                    fi = C['FOLDS'].index(f); use_fold(f)
                    for (b, x, a, h, args, kw) in cache:
                        lp, xv = top(h, args, kw, f, a); lp = lp.cpu().numpy()
                        if first:                                   # the split forward == the plain forward of the same fold model
                            cap['on'] = False
                            with torch.no_grad():
                                with amp(): full = model(input_ids=x, attention_mask=a, use_cache=False).last_hidden_state
                                m = a.unsqueeze(-1).float(); xx = (full.float() * m).sum(1) / m.sum(1).clamp(min=1)
                                ref = HEAD[f](xx).float().log_softmax(-1).cpu().numpy()
                            cap['on'] = True; dmax = float(np.abs(ref - lp).max())
                            log('%s %s split-forward check: max |dlogp| vs the plain forward %.2e' % (code, job, dmax))
                            if not np.isfinite(lp).all() or dmax > 1e-2: raise RuntimeError('%s: the split forward differs from the plain forward (%.3e)' % (code, dmax))
                            first = False
                        G[fi, b] = lp
                        if Fx is not None:
                            xv = xv.cpu().numpy()
                            if not np.isfinite(xv).all() or np.abs(xv).max() > 6e4: raise RuntimeError('%s: pooled features not finite / too large for fp16' % code)
                            Fx[fi, b] = xv.astype(np.float16)
                done += len(chunk); del cache
                el = time.time() - t1
                log('%s %s %d / %d passages | %.1f passages/s | left %.1f min' % (code, job, done, len(texts), done / el, (len(texts) - done) / max(done / el, 1e-9) / 60))
        for j in range(len(texts)):
            for fi, f in enumerate(C['FOLDS']):
                if (f in folds[j]) != bool(np.isfinite(G[fi, j]).all()): raise RuntimeError('%s %s: passage %d fold %s missing or extra' % (code, job, j, f))
        out[job] = G
        if Fx is not None: out[job + '_F'] = Fx
    hook.remove(); del model, SD, HEAD; gc.collect()
    if not C['CPU']: torch.cuda.empty_cache()
    return out

for code in CODES:
    t = time.time()
    res = run_model(code)
    np.savez(os.path.join(C['WORK'], 'res_%s.npz' % code), **res)
    log('%s DONE in %.1f min' % (code, (time.time() - t) / 60))
log('ALL DONE %s' % CODES)