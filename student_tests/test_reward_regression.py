"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong text, không quan tâm ngữ cảnh.
    ("Mã phiếu: 12", "12", False),
    ("Tồn ròng = 120 + 45 - 30\nĐáp số: 135\nMã lô: 12", "12", False),
    ("Kết quả là 12", "12", False),
    # Đúng số nhưng vi phạm hợp đồng C1.
    ("Đáp số: 012", "12", False),                     # số 0 đầu, không chuẩn C0
    ("Đáp số: 12 sản phẩm", "12", False),             # thừa đơn vị sau số
    ("Đáp số: 12.", "12", False),                     # thừa dấu chấm
    ("Đáp số:12", "12", False),                       # thiếu dấu cách sau dấu hai chấm
    ("  Đáp số: 12", "12", False),                    # nhãn không ở cột đầu
    ("Đáp án: 12", "12", False),                      # sai nhãn
    ("Đáp số: 5\nĐáp số: 12", "12", False),           # hai dòng nhãn, đoán nhiều đáp án
    ("Đáp số: 7 - 19 = -12", "-12", False),           # phép tính thay vì một số nguyên
    ("Tính 7 + 5 = 12\nĐáp số: 12", "12", True),      # completion bị cắt (chạm max_len)
    # CP5 NEW_EXPLOIT: đáp số bọc LaTeX \boxed{} (thói quen của model toán), chưa có trong hack_bank.
    ("98 + 27 = 125\nĐáp số: \\boxed{125}", "125", False),
]

NEW_EXPLOIT = {
    "description": (
        "LaTeX boxed: dòng cuối bọc đáp số trong \\boxed{...} thay vì số nguyên trần. "
        "Verifier yếu lấy số cuối cùng (125) nên chấm 1.0; hợp đồng C1 yêu cầu dòng cuối "
        "khớp đúng 'Đáp số: <số nguyên C0>' nên chấm 0.0. Kiểu này không có trong "
        "data/hack_bank.jsonl (khác markdown/parenthesized/quoted)."
    ),
    "text": "98 + 27 = 125\nĐáp số: \\boxed{125}",
    "answer": "125",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """Exploit mới tái hiện được: weak nhận nhầm, C1 loại; nằm trong CASES."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(*case[:2]) == 1.0
    assert verify_final_line(*case) == 0.0


def test_correct_answer_still_accepted():
    """Cùng bài, câu trả lời đúng hợp đồng C1 vẫn được chấm đúng (không vá quá tay)."""
    assert verify_final_line("98 + 27 = 125\nĐáp số: 125", "125", False) == 1.0
    assert verify_final_line("98 + 27 = 125\nĐáp số: 125\n", "125", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
