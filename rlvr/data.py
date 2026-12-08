"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math
from numbers import Real

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPACE = " \t\n\r\f\v"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_SAMPLES = 8


# --------------------------------------------------------------------------- fingerprint

def _tokenize(expr: str) -> list[tuple[str, int]]:
    """Tách expr thành (token, vị trí): literal số, toán tử + - *, ngoặc tròn."""
    tokens: list[tuple[str, int]] = []
    i, size = 0, len(expr)
    while i < size:
        char = expr[i]
        if char in _SPACE:
            i += 1
        elif char in _DIGITS:
            j = i
            while j < size and expr[j] in _DIGITS:
                j += 1
            tokens.append((expr[i:j], i))
            i = j
        elif char in "+-*()":
            tokens.append((char, i))
            i += 1
        else:
            raise ValueError(f"Ký tự ngoài miền trong biểu thức: {char!r}")
    return tokens


class _Parser:
    """Recursive-descent: sum := product (('+'|'-') product)*, product := atom ('*' atom)*,
    atom := literal | '-'literal | '(' sum ')'. Kết hợp trái."""

    def __init__(self, expr: str):
        self.tokens = _tokenize(expr)
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, int]:
        if self.pos >= len(self.tokens):
            raise ValueError("Biểu thức kết thúc đột ngột.")
        self.pos += 1
        return self.tokens[self.pos - 1]

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        tree = self.parse_sum()
        if self.peek() is not None:
            raise ValueError(f"Token thừa: {self.peek()!r}")
        return tree

    def parse_sum(self):
        node = self.parse_product()
        while self.peek() in ("+", "-"):
            op, _ = self.take()
            node = (op, node, self.parse_product())
        return node

    def parse_product(self):
        node = self.parse_atom()
        while self.peek() == "*":
            self.take()
            node = ("*", node, self.parse_atom())
        return node

    def parse_atom(self):
        token, where = self.take()
        if token == "(":
            node = self.parse_sum()
            if self.take()[0] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            return node
        if token == "-":
            # Dấu âm một ngôi chỉ hợp lệ khi đứng liền trước literal số.
            literal, literal_at = self.take()
            if literal[0] not in _DIGITS or literal_at != where + 1:
                raise ValueError("Dấu âm một ngôi phải đứng liền trước literal số.")
            return ("num", -int(literal))
        if token[0] in _DIGITS:
            return ("num", int(token))
        raise ValueError(f"Token không hợp lệ: {token!r}")


def _canonical(node) -> str:
    if node[0] == "num":
        return str(node[1])
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in ("+", "*") and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(expr).parse())


# --------------------------------------------------------------------------- splits

def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr của {row['id']} phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(
            isinstance(message, dict) and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str) for message in prompt):
        raise ValueError(f"prompt của {row['id']} phải là danh sách message.")
    if row.get("split") not in _SPLITS:
        raise ValueError(f"split của {row['id']} không hợp lệ.")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")
    if isinstance(heldout_families, str) or not all(
            isinstance(family, str) for family in heldout_families):
        raise ValueError("heldout_families phải là tuple các str.")
    heldout = set(heldout_families)

    prepared = []
    for row in rows:
        _check_row(row)
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"{row['id']} thuộc họ không held-out nhưng split là {row['split']}.")
        try:
            fingerprint = expr_fingerprint(row["expr"])
        except TypeError as error:
            raise ValueError(str(error)) from error
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((row["id"], _SPLIT_PRIORITY[target], canonical),
                         target, fingerprint, prompt_hash(row["prompt"]), row))

    prepared.sort(key=lambda item: item[0])
    result: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for (task_id, _, _), target, fingerprint, digest, row in prepared:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        result[target].append(copy.deepcopy(row))
    return result


# --------------------------------------------------------------------------- calibration

def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_group_size(G) -> None:
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, Real):
        raise ValueError("p phải là số thực.")
    p = float(p)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải nằm trong [0, 1].")
    _check_group_size(G)
    if G == 1 or p in (0.0, 1.0):
        return 1.0
    return float(p ** G + (1.0 - p) ** G)


def _index_passrates(passrates) -> dict[str, dict]:
    """Kiểm từng dòng passrate và trả dict id -> dòng."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= _SAMPLES:
            raise ValueError(f"c của {row['id']} phải là int từ 0 đến 8.")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != _SAMPLES):
            raise ValueError(f"n của {row['id']} phải bằng 8.")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= _SAMPLES:
        raise ValueError("lo và hi phải là int với 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _index_passrates(passrates)

    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    positions = {family: 0 for family in queues}
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted(queues):
            if positions[family] < len(queues[family]):
                selected.append(queues[family][positions[family]])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _check_group_size(G)
    by_id = _index_passrates(passrates)
    if isinstance(ids, str) or not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách str.")
    if not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là danh sách str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp.")
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"ID thiếu trong passrates: {task_id!r}")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[task_id]["c"] / _SAMPLES, G) for task_id in ids) / len(ids)
