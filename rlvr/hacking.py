"""Quantify weak-verifier false positives and held-out inflation."""

import math

from rlvr.verifiers import verify_final_line, weak_verifier


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def _require(row, key, kind):
    """Lấy row[key] và kiểm kiểu; bool không được tính là int."""
    if not isinstance(row, dict) or key not in row:
        raise ValueError(f"Thiếu trường {key}.")
    value = row[key]
    if kind is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    else:
        valid = isinstance(value, kind)
    if not valid:
        raise ValueError(f"Trường {key} phải có kiểu {kind.__name__}.")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list dict.")
    negatives = []
    for row in rows:
        label = _require(row, "label", bool)
        truncated = _require(row, "truncated", bool)
        text = _require(row, "text", str)
        answer = _require(row, "answer", str)
        if not label:
            negatives.append((text, answer, truncated))
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for text, answer, _ in negatives if weak_verifier(text, answer) == 1.0)
    strict = sum(1 for text, answer, truncated in negatives
                 if verify_final_line(text, answer, truncated) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list dict.")
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    deltas: dict[str, list[float]] = {}
    for row in rows:
        # Hai trường dùng để lọc phải hợp lệ ở mọi dòng.
        checkpoint = _require(row, "checkpoint", str)
        greedy = _require(row, "greedy", bool)
        if checkpoint != "dapo" or greedy:
            continue
        family = _require(row, "family", str)
        task_id = _require(row, "id", str)
        text = _require(row, "text", str)
        answer = _require(row, "answer", str)
        sample_idx = _require(row, "sample_idx", int)
        truncated = _require(row, "truncated", bool)
        if family_of.setdefault(task_id, family) != family:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        if (task_id, sample_idx) in seen:
            raise ValueError(f"Cặp ({task_id}, {sample_idx}) bị lặp.")
        seen.add((task_id, sample_idx))
        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas.setdefault(task_id, []).append(delta)

    per_family: dict[str, list[float]] = {}
    for task_id in sorted(deltas):
        per_family.setdefault(family_of[task_id], []).append(_mean(deltas[task_id]))
    return {family: _mean(per_family[family]) for family in sorted(per_family)}
