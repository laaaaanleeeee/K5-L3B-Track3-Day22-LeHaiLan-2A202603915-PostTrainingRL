"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng J1 (tương tự C1 nhưng cho JSON):
- Toàn bộ completion (bỏ whitespace hai đầu) là đúng MỘT object JSON.
- Object có đúng một khóa "net_quantity", không khóa thừa, không khóa trùng.
- Giá trị là số nguyên JSON: không phải bool, float (12.0, 1e1), chuỗi ("12"),
  null, NaN/Infinity.
- Giá trị khớp answer (str nguyên chuẩn C0) và completion không bị cắt.

Chỉ dùng thư viện chuẩn. Không phụ thuộc và không sửa rlvr/verifiers.py.
"""

import json
import re

_KEY = "net_quantity"
_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    """Completion vi phạm hợp đồng J1."""


def _no_duplicate_keys(pairs):
    # json.loads mặc định giữ giá trị CUỐI khi trùng khóa và im lặng bỏ qua
    # giá trị đầu, nên {"net_quantity": 5, "net_quantity": 12} sẽ lọt nếu không chặn.
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("Khóa trùng.")
    return dict(pairs)


def _reject_constant(name):
    raise _Reject(f"Không nhận hằng {name}.")


def _reject_float(text):
    raise _Reject(f"Không nhận số thực {text}.")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng J1, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(
            text.strip(),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,   # NaN, Infinity, -Infinity
            parse_float=_reject_float,         # 12.0, 1e1, 1.2E+1
        )
    except (ValueError, RecursionError):  # gồm JSONDecodeError và _Reject
        return None
    if not isinstance(obj, dict) or set(obj) != {_KEY}:
        return None
    value = obj[_KEY]
    # bool là lớp con của int trong Python: true sẽ thành 1 nếu không chặn.
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 khi text đúng hợp đồng J1 và net_quantity == answer, ngược lại 0.0."""
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
