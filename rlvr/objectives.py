"""Scalar exercises for grouped policy objectives."""

import math
from numbers import Real

_ZERO_STD = 1e-8


def _finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} phải là số thực hữu hạn.")
    return float(value)


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _sample_std(values: list[float]) -> float:
    """Std mẫu (chia N - 1); một phần tử có std = 0."""
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, (list, tuple)):
        raise ValueError("rewards phải là list số.")
    values = [_finite(reward, "reward") for reward in rewards]
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương.")
    eps = _finite(eps, "eps")
    if eps < 0:
        raise ValueError("eps phải không âm.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none.")
    if len(values) % G:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not values:
        return [], 0.0

    batch_std = _sample_std(values) if scale == "batch" else 0.0
    advantages: list[float] = []
    zero_std_groups = 0
    groups = len(values) // G
    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean = _mean(group)
        group_std = _sample_std(group)
        std = batch_std if scale == "batch" else group_std
        if std <= _ZERO_STD:
            zero_std_groups += 1
        denominator = 1.0 if scale == "none" else std + eps
        for value in group:
            advantages.append(0.0 if denominator == 0 else (value - mean) / denominator + 0.0)
    return advantages, zero_std_groups / groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    ratio = _finite(ratio, "ratio")
    adv = _finite(adv, "adv")
    eps_low = _finite(eps_low, "eps_low")
    eps_high = eps_low if eps_high is None else _finite(eps_high, "eps_high")
    if ratio < 0 or eps_low < 0 or eps_high < 0:
        raise ValueError("ratio và hai epsilon phải không âm.")
    clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
    return -min(ratio * adv, clipped * adv) + 0.0


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, (list, tuple)) or not isinstance(mask, (list, tuple)):
        raise ValueError("per_token và mask phải là list lồng nhau.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")

    kept_rows: list[list[float]] = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, (list, tuple)) or not isinstance(flags, (list, tuple)):
            raise ValueError("Mỗi hàng phải là list.")
        if len(losses) != len(flags):
            raise ValueError("Hàng per_token và mask phải cùng độ dài.")
        kept = []
        for loss, flag in zip(losses, flags):
            loss = _finite(loss, "token loss")
            if isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
                raise ValueError("mask chỉ nhận int 0 hoặc 1.")
            if flag == 1:
                kept.append(loss)
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        return math.fsum(_mean(kept) if kept else 0.0 for kept in kept_rows) / len(kept_rows)
    total = sum(len(kept) for kept in kept_rows)
    if total == 0:
        return 0.0
    return math.fsum(loss for kept in kept_rows for loss in kept) / total
