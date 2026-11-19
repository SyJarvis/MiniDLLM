"""Grade the first-EOS answer. Conservative rules send unresolved meaning to review."""
import json
import re
import unicodedata


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def parse_json(text):
    try:
        return json.loads(text, object_pairs_hook=unique_object)
    except (TypeError, ValueError):
        return None


def format_matches(form, text):
    if form == "json_obj":
        value = parse_json(text)
        return isinstance(value, dict) and len(value) == 1 and all(isinstance(v, str) for v in value.values())
    if form == "json_arr":
        value = parse_json(text)
        return isinstance(value, list) and len(value) == 2 and all(isinstance(v, str) for v in value)
    return re.fullmatch(form, text) is not None


def neutral_answer(text):
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"^(?:正确答案|答案|答复|回答|结果|答案是|答案为)(?:\s*[:：]\s*)", "", text).strip()
    text = re.sub(r"^(?:答案|结果)(?:是|为)\s*", "", text).strip()
    text = text.rstrip("。.!！").strip()
    for left, right in (("“", "”"), ("「", "」"), ("《", "》"), ("**", "**"), ("`", "`"), ('"', '"')):
        if text.startswith(left) and text.endswith(right) and len(text) > len(left) + len(right):
            text = text[len(left):-len(right)].strip()
    return text


def chinese_number(number):
    digits = "零一二三四五六七八九"
    if number < 10:
        return digits[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        return (digits[tens] if tens > 1 else "") + "十" + (digits[ones] if ones else "")
    if number < 1000:
        hundreds, rest = divmod(number, 100)
        return digits[hundreds] + "百" + ("零" if 0 < rest < 10 else "") + (
            digits[1] + chinese_number(rest) if 10 <= rest < 20 else chinese_number(rest) if rest else "")
    return str(number)


ALIASES = {
    "fact_01": ["安培(A)", "A"],
    "fact_02": ["零摄氏度", "0摄氏度", "0°C", "0度", "零度"],
    "fact_06": ["三条", "三条边", "3条边", "3条"],
    "fact_10": ["12枚", "十二枚", "12个", "十二个"],
    "fact_11": ["亚细亚洲"],
    "fact_12": ["水银"],
    "fact_14": ["北方", "北面", "北方向", "正北", "北边"],
    "extract_03": ["七楼", "7楼"],
    "extract_09": ["二十一度", "21度"],
    "extract_11": ["铜制", "铜质"],
}
# Neutral units preserve the numeric answer to each specific word problem.
MATH_UNITS = ["盒", "枚", "", "米", "厘米", "页", "分钟", "枚", "楼", "元", "颗", "", "", "颗", "天"]
FORMAT_SEQUENCE = {"format_01", "format_02", "format_05", "format_07", "format_08",
                   "format_09", "format_10", "format_11", "format_12", "format_13", "format_14"}


def compact_sequence(value, numeric=False):
    # Strip only task delimiters. All letters and all Han characters are kept.
    separators = r"[\s,、，:;；]+" if numeric else r"[\s|,、，+*:()\[\]\-]+"
    return re.sub(separators, "", value).casefold()


def decide_content(item, text):
    if not text:
        return False, "empty answer"
    if text in item["answers"]:
        return True, "exact reference"
    clean = neutral_answer(text)
    expected = item["answers"][0]
    if item["form"] in ("json_obj", "json_arr"):
        source, reference = parse_json(clean), parse_json(expected)
        if source is not None:
            return source == reference, "compared parsed JSON value"
        if item["id"] == "format_03" and re.fullmatch(r"灯\s*[=:：]\s*亮", clean):
            return True, "matching key and value outside JSON"
        if item["id"] == "format_15" and compact_sequence(clean) == "左右":
            return True, "matching ordered content outside JSON"
        return None, "manual review of unparsed answer"
    aliases = list(item["answers"]) + ALIASES.get(item["id"], [])
    if expected.isascii() and expected.isdigit():
        n = int(expected)
        if item["category"] != "extract":
            aliases += [str(n), chinese_number(n)]
        if item["category"] == "math":
            unit = MATH_UNITS[int(item["id"].split("_")[-1]) - 1]
            aliases.extend(value + unit for value in (str(n), chinese_number(n)))
    if any(clean.casefold() == alias.casefold() for alias in aliases):
        return True, "recognized complete answer"
    if item["id"] in FORMAT_SEQUENCE:
        numeric = item["id"] in {"format_08", "format_11"}
        if compact_sequence(clean, numeric) == compact_sequence(expected, numeric):
            if numeric and clean.replace(" ", "").isdigit() and len(clean.split()) == 1:
                return None, "ambiguous unseparated numbers"
            return True, "matching ordered content"
    if re.fullmatch(r"[+-]?[0-9]+", clean) and expected.isascii() and expected.isdigit():
        if item["category"] != "extract":
            return int(clean) == int(expected), "numeric value"
        return False, "different numeric literal"
    # A constrained incorrect sequence or code can be rejected mechanically.
    if item["category"] == "format" and format_matches(item["form"], text):
        return False, "well-formed but different answer"
    if item["form"] in ("[A-Z]{2}", "[A-Z]{3}") and re.fullmatch(r"[A-Za-z]{2,3}", clean):
        return False, "different letter code"
    return None, "human review for synonyms, explanation, contradictions or incorrect answers"


def score(item, answer):
    """Return content=True/False/None, independent format, strict and review flag."""
    # Generated wrappers sometimes put a newline before the first word.
    text = answer.replace("\r\n", "\n").replace("\r", "\n").strip()
    content, reason = decide_content(item, text)
    form = format_matches(item["form"], text)
    return dict(content=content, format=form, strict=bool(content and form),
                needs_review=content is None, reason=reason)
