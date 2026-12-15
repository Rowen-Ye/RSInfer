import torch
from kernels.qwen4.gdn import gdn


def test_gdn_ragged_prefill_and_decode():
    torch.manual_seed(13)
    cfg = dict(linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4,
               linear_value_head_dim=4, rms_norm_eps=1e-6, linear_conv_kernel_dim=4)
    w = {k + ".weight": torch.randn(n, 8) * .2 for k, n in
         [("in_proj_qkv", 32), ("in_proj_z", 16), ("in_proj_b", 4), ("in_proj_a", 4)]}
    w.update({"conv1d.weight": torch.randn(32, 1, 4), "A_log": torch.randn(4),
              "dt_bias": torch.randn(4), "out_proj.weight": torch.randn(8, 16), "norm.weight": torch.ones(4)})
    x = torch.randn(7, 8)
    def run(z, lengths, conv, state):
        return gdn(z, w, cfg, torch.tensor(lengths), conv, state)
    conv, state = torch.zeros(2, 3, 32), torch.zeros(2, 4, 4, 4)
    a, b = conv.clone(), state.clone()
    out = run(x, [3, 4], conv, state)
    first = run(x[[0, 1, 3, 4, 5]], [2, 3], a, b)
    last = run(x[[2, 6]], [1, 1], a, b)
    torch.testing.assert_close(out[[0, 1, 3, 4, 5]], first)
    torch.testing.assert_close(out[[2, 6]], last)
    torch.testing.assert_close(a, conv)
    torch.testing.assert_close(b, state)


def test_qwen4_uses_sigmoid_output_gate() -> None:
    from kernels.qwen4_gdn import output
    y = torch.tensor([[[1.0, -1.0]]])
    w = {"norm.weight": torch.ones(2), "out_proj.weight": torch.eye(2)}
    torch.testing.assert_close(output(y, torch.zeros_like(y), w, 1e-6), y[:, 0] * 0.5)
