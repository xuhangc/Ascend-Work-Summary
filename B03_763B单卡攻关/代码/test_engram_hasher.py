"""Test the engram n-gram hasher pipeline (tokenizer + compressed vocab + hash)."""
import sys
import time

sys.path.insert(0, "/root/work/ascend-lab/b03/ref_patched")
import torch
from transformers import AutoTokenizer

t0 = time.time()
tok = AutoTokenizer.from_pretrained("/root/work/models/DSv41/meta")
print(f"tokenizer loaded: vocab={len(tok)} ({time.time() - t0:.1f}s)", flush=True)


class A:
    pass


a = A()
a.engram_layer_ids = (1, 14)
a.engram_max_ngram_size = 4
a.engram_vocab_size = 16000000
a.engram_n_heads = 8
a.engram_head_dim = 256
a.engram_num_embeddings = (384006168, 384016682)
a.engram_pad_id = 2
a.engram_compressed_vocab_size = 99092
a.max_batch_size = 1
a.max_seq_len = 4096

from engram import EngramLayout, NgramHashState

t0 = time.time()
layout = EngramLayout.from_args(a)
print(f"layout built ({time.time() - t0:.1f}s): primes shape per layer "
      f"{len(layout.primes)}x{len(layout.primes[0])}x{len(layout.primes[0][0])}",
      flush=True)

t0 = time.time()
hasher = NgramHashState(a, layout, tok)
print(f"hasher built ({time.time() - t0:.1f}s)", flush=True)

ids = torch.randint(0, len(tok), (1, 12))
t0 = time.time()
h = hasher(ids, 0)
print(f"hash ok: shape={tuple(h.shape)} dtype={h.dtype} "
      f"range=[{h.min().item()}, {h.max().item()}] ({time.time() - t0:.2f}s)",
      flush=True)
# expected: [B, L, n_engram_layers=2, n_hash_cols=(4-1)*8=24]
assert h.shape == (1, 12, 2, 24), h.shape
print("ENGRAM-HASHER-OK", flush=True)
