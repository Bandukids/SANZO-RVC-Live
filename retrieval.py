"""FAISS retrieval at HuBERT's native 50 Hz, before frame duplication."""
from pathlib import Path
import sys
import numpy as np


def backend():
    vendor = Path(__file__).resolve().parent / '.runtime'
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    try:
        import faiss
    except (ImportError, OSError) as exc:
        raise ValueError('缺少 faiss-cpu，请安装后重试，或把索引强度调为 0。') from exc
    faiss.omp_set_num_threads(2)
    return faiss


class Retriever:
    def __init__(self, path, dimension, strength):
        faiss = backend()
        if not 0 < path.stat().st_size <= 768_000_000:
            raise ValueError('索引为空或超过 768 MB，请换用压缩索引。')
        # Byte IO also supports Chinese Windows paths.
        data = np.fromfile(path, dtype=np.uint8)
        if data[:4].tobytes() not in (b'IwFl', b'IxF2'):
            raise ValueError('请选择 FAISS IVF Flat 或 Flat L2 索引。')
        index = faiss.deserialize_index(data)
        if index.d != dimension or index.metric_type != faiss.METRIC_L2:
            raise ValueError(f'索引与音色不匹配，当前音色需要 {dimension} 维 L2 索引。')
        if not index.is_trained or not index.ntotal:
            raise ValueError('索引没有向量，请使用 added 索引。')
        if hasattr(index, 'nprobe'):
            index.nprobe = 1
        self.index, self.strength = index, strength/100

    @staticmethod
    def query(features):
        return features[0].detach().float().cpu().contiguous().numpy()

    def blend(self, features, query=None):
        import torch
        if query is None:
            query = self.query(features)
        dist, ids, near = self.index.search_and_reconstruct(query, min(8, self.index.ntotal))
        ok = (ids >= 0) & np.isfinite(dist)
        near[~ok] = 0
        weights = np.where(ok, 1 / np.maximum(dist.astype('float64'), 1e-6)**2, 0)
        total = weights.sum(1, keepdims=True)
        weights /= np.maximum(total, 1e-30)
        target = np.einsum('ij,ijk->ik', weights.astype('float32'), near)
        missing = (total[:,0] == 0) | ~np.isfinite(target).all(1)
        target[missing] = query[missing]
        return torch.lerp(features.float(), torch.from_numpy(target)[None].to(features.device), self.strength)


def build(path, features):
    faiss = backend()
    bank = np.ascontiguousarray(np.concatenate(features), dtype=np.float32)
    n, dim = bank.shape
    if dim != 768 or n < 1 or not np.isfinite(bank).all():
        raise ValueError('无法创建索引，请检查训练特征。')
    flat = faiss.IndexFlatL2(dim)
    if n < 2048:
        index = flat
    else:
        index = faiss.IndexIVFFlat(flat, dim, min(n//40, int(np.sqrt(n)*3)))
        index.cp.niter = 12
        index.train(bank)
    index.add(bank)
    faiss.serialize_index(index).tofile(path)
