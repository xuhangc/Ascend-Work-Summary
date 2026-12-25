import json, re, os, collections
p='/root/work/models/Qwen4-35B-A3B/model.safetensors.index.json'
d=json.load(open(p))
wm=d.get('weight_map',{})
print('metadata:', d.get('metadata'))
print('total_tensors:', len(wm))
files=collections.Counter(wm.values())
print('num_shard_files_in_index:', len(files))
print('shard_tensor_counts:', dict(sorted(files.items())))
# verify all shard files exist on disk
missing=[]; present=[]
for f in sorted(files):
    fp='/root/work/models/Qwen4-35B-A3B/'+f
    (present if os.path.exists(fp) else missing).append((f, os.path.getsize(fp) if os.path.exists(fp) else None))
print('shards_present:', len(present), 'shards_missing:', missing)
print('total_bytes_on_disk_sum:', sum(s for _,s in present))
# top-level prefixes
def top(k):
    parts=k.split('.')
    return '.'.join(parts[:2]) if len(parts)>=2 else parts[0]
print('top_prefix_counts:', collections.Counter(top(k) for k in wm))
# layer numbers
layers=sorted(set(int(m.group(1)) for k in wm for m in [re.search(r'layers\.(\d+)\.', k)] if m))
print('language_layers:', layers, 'count=', len(layers))
vlayers=sorted(set(int(m.group(1)) for k in wm for m in [re.search(r'vision_model\.layers\.(\d+)\.', k)] if m))
print('vision_layers:', vlayers, 'count=', len(vlayers))
# expert ids
exps=sorted(set(int(m.group(1)) for k in wm for m in [re.search(r'experts\.(\d+)\.', k)] if m))
print('expert_ids_count:', len(exps), 'min/max:', (exps[0], exps[-1]) if exps else None)
# sample names per category
def sample(pred, n=12):
    out=[k for k in sorted(wm) if pred(k)][:n]
    print('---', pred.__name__ if hasattr(pred,'__name__') else '', len(out)); [print(' ',x) for x in out]
sample(lambda k: 'layers.0.' in k and 'expert' not in k)
sample(lambda k: 'layers.0.' in k and 'experts' in k)
sample(lambda k: 'layers.3.' in k and 'expert' not in k)
sample(lambda k: 'mtp' in k.lower() or 'multi_token' in k.lower())
sample(lambda k: 'ngram' in k.lower())
sample(lambda k: 'vision_model' in k)
sample(lambda k: 'ple' in k.lower() or 'hyper' in k.lower() or 'hc_' in k.lower())
sample(lambda k: 'indexer' in k.lower())
sample(lambda k: 'linear_attn' in k.lower() or 'in_proj' in k.lower() or 'conv' in k.lower())
# unique leaf patterns (replace layer/expert numbers)
def leaf(k):
    k=re.sub(r'layers\.\d+', 'layers.N', k)
    k=re.sub(r'experts\.\d+', 'experts.E', k)
    k=re.sub(r'\.weight$', '', k)
    return k
print('unique_leaf_patterns:', len(set(leaf(k) for k in wm)))
for pat,c in collections.Counter(leaf(k) for k in wm).most_common(80):
    print(f'  {c:5d}  {pat}')
# dtype distribution via reading safetensors headers of a few shards (pure python, no torch)
import struct
def read_header(fp):
    with open(fp,'rb') as f:
        n=struct.unpack('<Q', f.read(8))[0]
        hdr=json.loads(f.read(n))
    return hdr
# scan first 3 shards + last shard for dtype counts (avoid reading 106GB)
tot_dtype=collections.Counter(); tot_shapes={}
for fn in ['model-00001-of-00033.safetensors','model-00012-of-00033.safetensors','model-00033-of-00033.safetensors']:
    h=read_header('/root/work/models/Qwen4-35B-A3B/'+fn)
    print('header', fn, 'tensors:', len([k for k in h if k!='__metadata__']))
    for k,v in h.items():
        if k=='__metadata__': continue
        tot_dtype[v['dtype']]+=1
        if k not in tot_shapes: tot_shapes[k]=v['shape']
    print('  sample shapes:', list(tot_shapes.items())[:3])
print('dtype_counts_sampled_shards:', dict(tot_dtype))
# ngram / embed shapes
for k in sorted(tot_shapes):
    if 'ngram' in k.lower() or 'embed' in k.lower() or 'lm_head' in k.lower():
        print('EMBED', k, tot_shapes[k])
# total param estimate from all shard headers would be heavy; estimate via metadata total_size
print('metadata_total_size:', d.get('metadata',{}).get('total_size'))
# count tensors per layer type sample: layers.0 vs layers.3 vs layers.39
for L in [0,1,2,3,39]:
    ks=[k for k in wm if f'layers.{L}.' in k]
    print(f'layer {L} tensor_count:', len(ks))
print('non-layer tensors:', [k for k in sorted(wm) if '.layers.' not in k][:40])
print('non-layer count:', sum(1 for k in wm if '.layers.' not in k))
