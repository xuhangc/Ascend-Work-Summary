"""A06 数据不重叠验证: 复刻 train_pretrain.py 的 DistributedSampler 设置,
比较 rank0/rank1 首 batch 样本索引是否无交集 (任务要求: 两rank首batch样本索引无交集)."""
import os, sys, json
sys.path.insert(0, '/root/work/minimind-ascend')
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import PretrainDataset
from transformers import AutoTokenizer

def main():
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    tok = AutoTokenizer.from_pretrained('/root/work/minimind-ascend/model')
    ds = PretrainDataset('/root/work/minimind_data/pretrain_subset4k.jsonl', tok, max_length=340)
    sampler = DistributedSampler(ds)   # 与训练脚本一致: 默认 seed=0, drop_last=False
    sampler.set_epoch(0)
    # 取该 rank 的首 2 个 batch 的样本索引 (batch_size=8, 与训练一致)
    it = iter(sampler)
    first_batch = [next(it) for _ in range(8)]
    second_batch = [next(it) for _ in range(8)]
    gathered = [None, None]
    dist.all_gather_object(gathered, {"rank": rank, "first": first_batch, "second": second_batch, "dataset_len": len(ds)})
    if rank == 0:
        r0, r1 = gathered
        inter_first = set(r0["first"]) & set(r1["first"])
        inter_two = set(r0["first"] + r0["second"]) & set(r1["first"] + r1["second"])
        union_first = set(r0["first"]) | set(r1["first"])
        out = {
            "dataset_len": r0["dataset_len"],
            "rank0_first_batch_indices": r0["first"],
            "rank1_first_batch_indices": r1["first"],
            "rank0_second_batch_indices": r0["second"],
            "rank1_second_batch_indices": r1["second"],
            "intersection_first_batch": sorted(inter_first),
            "intersection_first_two_batches": sorted(inter_two),
            "union_first_batch_size": len(union_first),
            "NO_OVERLAP_first_batch": len(inter_first) == 0,
            "NO_OVERLAP_two_batches": len(inter_two) == 0,
            "FULL_COVERAGE": len(r0["first"] + r0["second"]) + len(r1["first"] + r1["second"]) == len(union_first),
        }
        os.makedirs('/root/work/results_a06', exist_ok=True)
        with open('/root/work/results_a06/a06_sampler_overlap.json', 'w') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    main()
