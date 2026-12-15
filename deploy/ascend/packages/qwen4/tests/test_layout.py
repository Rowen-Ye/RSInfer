"""Fixtures use ModelSlim's on-disk axis order, including the two different bias widths."""
import pytest
import torch
from models.qwen4_config import Layout, small_config, states


def test_per_rank_layout_and_missing_keys():
    cfg = small_config()
    part = Layout(cfg, 1, 2)
    p = "model.language_model.layers.0."
    assert not part.wants_weight(p + "mlp.experts.0.up_proj.weight")
    assert part.wants_weight(p + "mlp.experts.3.up_proj.weight")
    assert not part.wants_weight("mtp.fc_hidden.weight")
    assert not part.wants_weight("model.visual.blocks.0.x")
    target = {d.name: torch.empty(d.shape, dtype=part.dtype(d)) for d in part.decls}
    name = p + "linear_attn.in_proj_qkv.weight"
    src = torch.arange(32 * cfg["hidden_size"], dtype=torch.bfloat16).view(32, -1)
    with pytest.raises(ValueError, match="missing"):
        part.load_weights([(name, src)], target)
    torch.testing.assert_close(target[name], torch.cat([src[4:8], src[12:16], src[24:32]]))
    with pytest.raises(ValueError, match="shape"):
        part.load_weights([(name, src[:8])], target)
    assert {s.kind for s in states(part.local, 4)} == {"kv.paged", "swa.slots"}


def test_bad_mesh():
    with pytest.raises(ValueError):
        Layout(small_config(), 0, 3)
