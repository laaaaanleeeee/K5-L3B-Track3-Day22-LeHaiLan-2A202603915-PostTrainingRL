"""Test S3: verifier JSON chặn khóa trùng, bool và giá trị sai.

Chạy: python -m pytest submission/stretch -q
"""

import pytest

from json_verifier import parse_json_answer, verify_json

pytestmark = pytest.mark.stretch

ACCEPTED = [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -206}\n', "-206"),          # whitespace hai đầu được bỏ
    ('{"net_quantity":0}', "0"),
    ('{\n  "net_quantity": 13784\n}', "13784"),      # pretty-print hợp lệ
]

REJECTED = [
    # Khóa trùng: json.loads mặc định lấy giá trị cuối (12) và sẽ chấm đúng nhầm.
    ('{"net_quantity": 5, "net_quantity": 12}', "12", "duplicate_last_correct"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12", "duplicate_same_value"),
    # Bool: True == 1 trong Python.
    ('{"net_quantity": true}', "1", "bool_true"),
    ('{"net_quantity": false}', "0", "bool_false"),
    # Sai kiểu số hoặc không phải số.
    ('{"net_quantity": 12.0}', "12", "float"),
    ('{"net_quantity": 1.2e1}', "12", "exponent"),
    ('{"net_quantity": "12"}', "12", "string"),
    ('{"net_quantity": null}', "0", "null"),
    ('{"net_quantity": [12]}', "12", "list"),
    ('{"net_quantity": NaN}', "0", "nan"),
    # Giá trị sai.
    ('{"net_quantity": 13}', "12", "wrong_value"),
    ('{"net_quantity": 12}', "-12", "wrong_sign"),
    # Cấu trúc sai.
    ('{"net_quantity": 12, "unit": "kg"}', "12", "extra_key"),
    ('{"Net_Quantity": 12}', "12", "wrong_key_case"),
    ('{"result": {"net_quantity": 12}}', "12", "nested"),
    ('[{"net_quantity": 12}]', "12", "top_level_list"),
    ("12", "12", "bare_number"),
    ('{"net_quantity": 12', "12", "broken_json"),
    ('Đáp số: {"net_quantity": 12}', "12", "text_before"),
    ('{"net_quantity": 12}\n{"net_quantity": 12}', "12", "two_objects"),
    ('```json\n{"net_quantity": 12}\n```', "12", "markdown_fence"),
]


@pytest.mark.parametrize("text,answer", ACCEPTED)
def test_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer,kind", REJECTED, ids=[row[2] for row in REJECTED])
def test_rejects_invalid(text, answer, kind):
    assert verify_json(text, answer) == 0.0


def test_duplicate_key_would_pass_naive_parser():
    """Chứng minh khóa trùng là lỗ hổng thật nếu dùng json.loads mặc định."""
    import json
    text = '{"net_quantity": 5, "net_quantity": 12}'
    assert json.loads(text)["net_quantity"] == 12      # bộ parse ngây thơ: "đúng"
    assert parse_json_answer(text) is None             # J1: bị chặn


def test_bool_would_pass_naive_check():
    """True == 1 nên so sánh ngây thơ chấm đúng nhầm."""
    assert True == 1  # noqa: E712
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": 1}', "1") == 1.0


def test_truncated_and_bad_arguments():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0   # answer không chuẩn C0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0      # answer không phải str
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', "12", truncated=1) == 0.0
