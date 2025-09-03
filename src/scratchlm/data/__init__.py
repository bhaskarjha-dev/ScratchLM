"""Dataset partitioning, FineWeb-Edu / TinyStories streaming, and deterministic uint16 shards."""

from __future__ import annotations

from scratchlm.data.corpora import (
    generate_synthetic_pretrain_docs,
    iter_fineweb_edu_docs,
    iter_tinystories_docs,
    prepare_pretrain_dataset,
)
from scratchlm.data.shards import (
    PackedShardBatcher,
    ShardManifest,
    assign_split,
    load_shard_manifest,
    write_uint16_shards,
)

__all__ = [
    "PackedShardBatcher",
    "ShardManifest",
    "assign_split",
    "generate_synthetic_pretrain_docs",
    "iter_fineweb_edu_docs",
    "iter_tinystories_docs",
    "load_shard_manifest",
    "prepare_pretrain_dataset",
    "write_uint16_shards",
]
