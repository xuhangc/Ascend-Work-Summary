import json, struct, collections, glob, os, math
base='/root/work/models/Qwen4-35B-A3B/'
def read_header(fp):
    with open(fp,'rb') as f:
        n=struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n))
dtype_bytes={'BF16':2,'F16':2,'F32':4,'F64':8,'I64':8,'I32':4,'I8':1,'U8':1,'BOOL':1}
allh={}; dtypes=collections.Counter(); total_params=0; total_bytes_calc=0
for fp in sorted(glob.glob(base+'model-*.safetensors')):
    h=read_header(fp)
    for k,v in h.items():
        if k=='__metadata__': continue
        allh[k]=v; dtypes[v['dtype']]+=1
        n=1
        for s in v['shape']: n*=s
        total_params+=n; total_bytes_calc+=n*dtype_bytes.get(v['dtype'],2)
print('total_tensors_from_headers:', len(allh))
print('dtype_counts_all:', dict(dtypes))
print('total_params:', total_params, f'({total_params/1e9:.2f}B)')
print('calc_bytes:', total_bytes_calc)
def show(pred, label, limit=20):
    print(f'--- {label} ---')
    c=0
    for k in sorted(allh):
        if pred(k):
            print(f'  {k}  {allh[k]["dtype"]} {allh[k]["shape"]}')
            c+=1
            if c>=limit: break
show(lambda k: k.endswith('embed_tokens.weight') or k=='lm_head.weight', 'embed/lm_head')
show(lambda k: 'layers.0.mlp.experts' in k or 'layers.3.mlp.experts' in k, 'experts fused (layers 0,3)')
show(lambda k: 'layers.3.self_attn' in k and 'indexer' not in k, 'full-attn layers.3 self_attn')
show(lambda k: 'layers.3.self_attn.indexer' in k, 'indexer')
show(lambda k: 'layers.0.linear_attn' in k, 'linear_attn layer0')
show(lambda k: 'layers.0.mlp.shared' in k or 'layers.0.mlp.gate' in k, 'shared expert + gate layer0')
show(lambda k: 'layers.0.' in k and 'hyper_connection' in k, 'hyper_connection layer0')
show(lambda k: 'layers.1.ple' in k and 'ngram_embedding.shard_' not in k, 'ple non-shard')
show(lambda k: k.startswith('mtp.'), 'mtp all')
show(lambda k: 'visual.blocks.0.' in k, 'vision block0')
show(lambda k: 'visual' in k and 'blocks' not in k, 'vision non-block')
# param breakdown
def params(pred):
    return sum(math.prod(allh[k]['shape']) for k in allh if pred(k))
print('PARAMS ngram_embedding total:', params(lambda k: 'ngram_embedding.shard_' in k))
print('PARAMS experts fused all layers:', params(lambda k: '.mlp.experts.' in k))
print('PARAMS shared_expert:', params(lambda k: 'shared_expert' in k))
print('PARAMS embed+lm_head:', params(lambda k: k.endswith('embed_tokens.weight') or k=='lm_head.weight'))
print('PARAMS vision:', params(lambda k: k.startswith('model.visual')))
print('PARAMS mtp:', params(lambda k: k.startswith('mtp.')))
print('PARAMS linear_attn:', params(lambda k: '.linear_attn.' in k))
print('PARAMS self_attn:', params(lambda k: '.self_attn.' in k))
print('PARAMS ple non-ngram:', params(lambda k: '.ple.' in k and 'ngram_embedding.shard_' not in k))
# per-layer expert shape
for k in sorted(allh):
    if 'layers.0.mlp.experts' in k or 'layers.0.linear_attn.in_proj_qkv' in k:
        print('KEY', k, allh[k])
