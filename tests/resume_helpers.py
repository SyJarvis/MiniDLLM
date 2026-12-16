"""Shared state-comparison helpers for checkpoint resume tests."""
import torch


def assert_same(left, right, path="state"):
    if torch.is_tensor(left):
        assert torch.is_tensor(right) and left.shape == right.shape and left.dtype == right.dtype, path
        assert torch.isfinite(left).all() and torch.isfinite(right).all(), path
        assert torch.equal(left, right), path
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            assert_same(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for i, (a, b) in enumerate(zip(left, right)):
            assert_same(a, b, f"{path}[{i}]")
    else:
        assert left == right, (path, left, right)


def compare_optimizer_state(left, right, world_size=1, backend="gloo"):
    """Permit only measured FP32 NCCL reduction roundoff in AdamW moments."""
    assert left.keys() == right.keys(), "optimizer keys"
    assert_same(left["param_groups"], right["param_groups"], "optimizer param_groups")
    assert left["state"].keys() == right["state"].keys(), "optimizer state keys"
    allow_roundoff = backend == "nccl" and world_size > 1
    moments = []
    for parameter, values in left["state"].items():
        other = right["state"][parameter]
        assert values.keys() == other.keys(), f"optimizer state {parameter} keys"
        for key, value in values.items():
            path = f"optimizer_state_dict.state.{parameter}.{key}"
            if key not in ("exp_avg", "exp_avg_sq"):
                assert_same(value, other[key], path)
                continue
            candidate = other[key]
            assert torch.is_tensor(value) and torch.is_tensor(candidate), path
            assert value.shape == candidate.shape and value.dtype == candidate.dtype, path
            assert value.is_floating_point(), path
            assert torch.isfinite(value).all() and torch.isfinite(candidate).all(), path
            exact = torch.equal(value, candidate)
            difference = (value.double() - candidate.double()).abs().max().item() if value.numel() else 0.0
            scale = max(value.abs().max().item(), candidate.abs().max().item()) if value.numel() else 0.0
            bound = 0.0
            if allow_roundoff:
                assert value.dtype == torch.float32, path
                bound = world_size * torch.finfo(torch.float32).eps * scale
            moments.append(dict(path=path, shape=list(value.shape), dtype=str(value.dtype), exact=exact,
                                max_abs_diff=difference, scale=scale, bound=bound))
            assert difference <= bound, (path, difference, bound)
    return dict(exact=all(row["exact"] for row in moments), within_bound=True,
                rule="world_size * float32_eps * tensor_max_abs; no additive floor" if allow_roundoff else "exact",
                moments=moments)
