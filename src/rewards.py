"""Deterministic verification, formatting, and compression rewards for Caveman-RL."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any

FILLER_WORDS = frozenset({
    "a", "an", "the", "sure", "certainly", "therefore", "let's", "lets",
    "well", "actually", "basically", "clearly", "however", "furthermore",
    "additionally", "moreover", "please", "thank", "thanks", "hello", "okay", "ok",
})

_EQ_PATTERN = re.compile(r"\$\$.*?\$\$|\$.*?\$|\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)
_FRAC_PATTERN = re.compile(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}")
_NUM_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
_HASH_PATTERN = re.compile(r"####\s*([^\n]+)")


def completion_to_text(completion: Any) -> str:
    """Extract plain string content from either string or chat-message completion."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        return str(first.get("content", "")) if isinstance(first, dict) else str(first)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def split_think_and_answer(text: str) -> tuple[str, str, bool]:
    """Return (think_text, answer_text, has_clean_think) from a completion."""
    if text.count("<think>") == 1 and text.count("</think>") == 1:
        start, end = text.find("<think>"), text.find("</think>")
        if start < end:
            return text[start + 7 : end], text[end + 8 :], True
    if "<think>" in text and "</think>" not in text:
        return text[text.find("<think>") + 7 :], "", False
    if "</think>" in text:
        end = text.find("</think>")
        return text[:end].replace("<think>", ""), text[end + 8 :], False
    return "", text, False


def normalize_number(raw: str | None) -> str | None:
    """Normalize a numeric expression into a canonical decimal string."""
    if not raw:
        return None
    s = raw.strip()
    frac = _FRAC_PATTERN.search(s)
    if frac:
        try:
            s = format((Decimal(frac.group(1)) / Decimal(frac.group(2))).normalize(), "f")
        except (InvalidOperation, ZeroDivisionError):
            pass
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    for sym in ("$", "€", "£", "%"):
        s = s.replace(sym, "")
    matches = _NUM_PATTERN.findall(s)
    if not matches:
        return None
    try:
        dec = Decimal(matches[-1])
    except InvalidOperation:
        return None
    if dec == 0:
        return "0"
    norm = format(dec.normalize(), "f")
    return norm.rstrip("0").rstrip(".") if "." in norm else norm


def _extract_last_boxed(text: str) -> str | None:
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx == -1:
        return None
    brace_start = text.find("{", idx)
    depth = 0
    for pos in range(brace_start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : pos]
    return None


def extract_numeric_answer(text: str, allow_fallback: bool = True) -> str | None:
    """Deterministically extract final numeric answer outside unfinished <think>."""
    _, answer_text, _ = split_think_and_answer(text)
    if not answer_text.strip():
        return None
    hash_matches = _HASH_PATTERN.findall(answer_text)
    if hash_matches:
        val = normalize_number(hash_matches[-1])
        if val is not None:
            return val
    boxed = _extract_last_boxed(answer_text)
    if boxed is not None:
        val = normalize_number(boxed)
        if val is not None:
            return val
    return normalize_number(answer_text) if allow_fallback else None


def numbers_match(pred: str | None, gold: str | None) -> bool:
    """Compare normalized numeric predictions with exact Decimal tolerance."""
    p, g = normalize_number(pred), normalize_number(gold)
    if p is None or g is None:
        return False
    try:
        return abs(Decimal(p) - Decimal(g)) <= Decimal("1e-6")
    except InvalidOperation:
        return p == g


def compute_filler_density(text: str) -> float:
    """Compute fraction of filler/article words outside LaTeX equations and tags."""
    cleaned = text.replace("<think>", " ").replace("</think>", " ").replace("####", " ")
    cleaned = _EQ_PATTERN.sub(" ", cleaned)
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", cleaned.lower())
    return sum(1 for w in words if w in FILLER_WORDS) / len(words) if words else 0.0


def accuracy_reward(
    completions: list[Any],
    ground_truth: list[str] | None = None,
    answer: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Return 1.0 if extracted final number matches ground truth, else 0.0."""
    golds = ground_truth if ground_truth is not None else answer
    if golds is None:
        raise ValueError("accuracy_reward requires `ground_truth` or `answer`.")
    return [
        1.0 if numbers_match(extract_numeric_answer(completion_to_text(c)), g) else 0.0
        for c, g in zip(completions, golds, strict=True)
    ]


def format_reward(completions: list[Any], **kwargs: Any) -> list[float]:
    """Return +0.1 if completion has clean <think>...</think> and final #### <num>."""
    scores: list[float] = []
    for comp in completions:
        think_text, answer_text, has_clean_think = split_think_and_answer(completion_to_text(comp))
        has_hash = answer_text.count("####") == 1 and bool(
            re.fullmatch(r".*?####\s*\$?-?[\d,]+(?:\.\d+)?\.?", answer_text.strip(), re.DOTALL)
        )
        scores.append(0.1 if (has_clean_think and bool(think_text.strip()) and has_hash) else 0.0)
    return scores


def compression_reward(
    completions: list[Any],
    ground_truth: list[str] | None = None,
    answer: list[str] | None = None,
    completion_ids: list[list[int]] | None = None,
    tokenizer: Any = None,
    **kwargs: Any,
) -> list[float]:
    """Award up to +0.5 for short, filler-free completions ONLY when accuracy == 1.0."""
    acc_scores = accuracy_reward(completions, ground_truth=ground_truth, answer=answer)
    scores: list[float] = []
    for i, (comp, acc) in enumerate(zip(completions, acc_scores, strict=True)):
        if acc < 1.0:
            scores.append(0.0)
            continue
        text = completion_to_text(comp)
        if completion_ids is not None:
            tok_len = len(completion_ids[i])
        elif tokenizer is not None:
            tok_len = len(tokenizer.encode(text, add_special_tokens=False))
        else:
            tok_len = len(re.findall(r"\w+|[^\w\s]", text))
        len_bonus = 0.5 * max(0.0, 1.0 - tok_len / 250.0)
        scores.append(len_bonus - 0.15 * compute_filler_density(text))
    return scores
