"""S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu và cộng sự, 2025).

Dr. GRPO sửa hai thiên lệch của GRPO:

1. Thiên lệch độ khó (std bias). GRPO chia advantage cho std của nhóm. Nhóm gần
   như toàn đúng (hoặc toàn sai) có std nhỏ, nên advantage bị phóng to. Dr. GRPO
   chỉ trừ trung bình: A_i = r_i - mean(r).
2. Thiên lệch độ dài (length bias). GRPO lấy trung bình token trong từng
   completion (chia |o_i|) rồi mới trung bình các completion. Vì vậy mỗi token
   của completion dài nhận trọng số nhỏ hơn: completion sai mà dài bị phạt nhẹ
   hơn, nên model có xu hướng viết dài khi sai. Dr. GRPO chia tổng loss cho một
   HẰNG SỐ G * max_len, nên mọi token có cùng trọng số, không phụ thuộc độ dài.

Module chỉ dùng thư viện chuẩn và tái dùng rlvr/objectives.py (không sửa file đó).
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage Dr. GRPO: r_i - mean của nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss của các token mask=1, chia cho hằng số (số completion * max_len)."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    # Tái dùng aggregate_loss để kiểm đầu vào (kích thước, mask 0/1, số hữu hạn).
    aggregate_loss(per_token, mask, "dapo")
    if not per_token:
        return 0.0
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len.")
    total = math.fsum(loss for losses, flags in zip(per_token, mask)
                      for loss, flag in zip(losses, flags) if flag == 1)
    return total / (len(per_token) * max_len)


def token_weights(lengths: list[int], loss_type: str, max_len: int | None = None) -> list[float]:
    """Trọng số mỗi token của completion i trong loss gộp (đạo hàm loss theo token loss).

    grpo:    1 / (N * |o_i|)   — phụ thuộc độ dài từng completion.
    dapo:    1 / sum_j |o_j|   — như nhau trong batch, nhưng phụ thuộc tổng độ dài batch.
    dr_grpo: 1 / (N * max_len) — hằng số.
    """
    n = len(lengths)
    if loss_type == "grpo":
        return [1.0 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1.0 / sum(lengths)] * n
    if loss_type == "dr_grpo":
        if max_len is None:
            raise ValueError("dr_grpo cần max_len.")
        return [1.0 / (n * max_len)] * n
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")
