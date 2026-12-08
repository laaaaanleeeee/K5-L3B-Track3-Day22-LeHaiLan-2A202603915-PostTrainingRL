"""Test S4: Dr. GRPO so với GRPO/DAPO, mọi số kỳ vọng đều được TÍNH TAY.

Chạy: python -m pytest submission/stretch -q
"""

import math

import pytest

from dr_grpo import dr_grpo_advantages, dr_grpo_loss, token_weights
from rlvr.objectives import aggregate_loss, group_advantages

pytestmark = pytest.mark.stretch


# ---------------------------------------------------------------------------
# Ví dụ 1 — advantage, nhóm G = 4, rewards [1, 0, 0, 0]
#   mean = 1/4 = 0,25
#   Dr. GRPO: A = r - mean = [0,75; -0,25; -0,25; -0,25]
#   GRPO:     std mẫu = sqrt((0,75² + 3·0,25²) / 3) = sqrt(0,75/3) = 0,5
#             A = (r - mean) / (0,5 + 1e-4) ≈ [1,4997; -0,49990; -0,49990; -0,49990]
# ---------------------------------------------------------------------------
def test_advantage_hand_example():
    assert dr_grpo_advantages([1, 0, 0, 0], 4) == pytest.approx([0.75, -0.25, -0.25, -0.25])
    grpo, _ = group_advantages([1, 0, 0, 0], 4)
    assert grpo == pytest.approx([0.75 / 0.5001, -0.25 / 0.5001, -0.25 / 0.5001, -0.25 / 0.5001])


# ---------------------------------------------------------------------------
# Ví dụ 2 — thiên lệch độ khó (std bias), G = 8, bài gần giải xong: 7 đúng, 1 sai
#   mean = 7/8 = 0,875
#   std mẫu = sqrt((7·0,125² + 0,875²) / 7) = sqrt((0,109375 + 0,765625)/7)
#           = sqrt(0,125) ≈ 0,353553
#   GRPO, mẫu sai:     -0,875 / (0,353553 + 1e-4) ≈ -2,4742  (phóng to ~2,8 lần)
#   Dr. GRPO, mẫu sai: -0,875
# Với nhóm cân bằng 4/4: std = sqrt(8·0,25/7) ≈ 0,534522, GRPO ≈ ±0,9352 so với
# Dr. GRPO ±0,5. GRPO đẩy trọng số về phía bài gần như đã giải xong (hoặc gần như
# chưa giải được), Dr. GRPO thì không.
# ---------------------------------------------------------------------------
def test_std_bias_hand_example():
    rewards = [1, 1, 1, 1, 1, 1, 1, 0]
    std = math.sqrt(0.125)
    grpo, _ = group_advantages(rewards, 8)
    dr = dr_grpo_advantages(rewards, 8)
    assert dr[-1] == pytest.approx(-0.875)
    assert grpo[-1] == pytest.approx(-0.875 / (std + 1e-4))
    assert grpo[-1] / dr[-1] == pytest.approx(1 / (std + 1e-4))   # ≈ 2,828

    balanced = [1, 1, 1, 1, 0, 0, 0, 0]
    assert dr_grpo_advantages(balanced, 8) == pytest.approx([0.5] * 4 + [-0.5] * 4)
    grpo_balanced, _ = group_advantages(balanced, 8)
    assert grpo_balanced[0] == pytest.approx(0.5 / (math.sqrt(2 / 7) + 1e-4))


# ---------------------------------------------------------------------------
# Ví dụ 3 — gộp loss, hai completion dài 1 và 3 token, max_len = 4
#   per_token = [[-1], [1, 1, 1]], mask toàn 1
#   GRPO:     mean(-1/1, 3/3) = mean(-1, 1) = 0
#   DAPO:     (-1 + 3) / (1 + 3) = 2/4 = 0,5
#   Dr. GRPO: (-1 + 3) / (2 · 4) = 2/8 = 0,25
# Ba objective cho ba số khác nhau trên cùng một batch.
# ---------------------------------------------------------------------------
def test_loss_aggregation_hand_example():
    per_token, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_loss_respects_mask():
    # Token cuối của completion 2 bị mask: tổng giữ lại = -1 + 1 + 1 = 1, chia 2·4 = 8.
    assert dr_grpo_loss([[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 0]], max_len=4) == pytest.approx(0.125)


# ---------------------------------------------------------------------------
# Ví dụ 4 — thiên lệch độ dài: trọng số mỗi token, độ dài [1, 3], N = 2, max_len = 4
#   GRPO:     [1/(2·1), 1/(2·3)] = [0,5; 0,1667] — token của completion dài nhẹ hơn 3 lần
#   DAPO:     [1/4, 1/4]
#   Dr. GRPO: [1/8, 1/8]
# Nếu completion dài là câu SAI (advantage âm), GRPO phạt mỗi token của nó nhẹ hơn,
# nên model không bị đẩy ra khỏi các câu trả lời sai mà dài dòng.
# ---------------------------------------------------------------------------
def test_token_weights_hand_example():
    assert token_weights([1, 3], "grpo") == pytest.approx([0.5, 1 / 6])
    assert token_weights([1, 3], "dapo") == pytest.approx([0.25, 0.25])
    assert token_weights([1, 3], "dr_grpo", max_len=4) == pytest.approx([0.125, 0.125])


def test_dr_grpo_weight_independent_of_length():
    short = token_weights([2, 2], "dr_grpo", max_len=128)
    long = token_weights([2, 100], "dr_grpo", max_len=128)
    assert short == long
    assert token_weights([2, 2], "grpo") != token_weights([2, 100], "grpo")


def test_zero_std_group_still_zero():
    # Nhóm toàn đúng: Dr. GRPO cũng cho advantage 0, giống GRPO (không sửa vấn đề zero-std).
    assert dr_grpo_advantages([1.1] * 8, 8) == pytest.approx([0.0] * 8)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0, 1.0]], [[1, 1]], max_len=1)
    with pytest.raises(ValueError):
        token_weights([1, 2], "dr_grpo")
