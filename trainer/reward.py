from __future__ import annotations

import re


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_final_answer_from_text(text: str) -> str:
    """
    Best-effort extraction for a final answer from a model completion.

    Strategy:
    - Prefer patterns like '#### 42' or 'Final answer: 42'
    - Otherwise, take the last number-like token in the text
    """
    t = text.strip()
    # Prefer GSM8K-style marker
    m = re.search(r"####\s*(.+?)\s*$", t, flags=re.MULTILINE)
    if m:
        return m.group(1).strip()
    m = re.search(r"final\s+answer\s*[:=]\s*(.+?)\s*$", t, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return m.group(1).strip()
    nums = _NUM_RE.findall(t)
    if not nums:
        return ""
    return nums[-1].strip()


def normalize_answer(ans: str) -> str:
    ans = ans.strip()
    ans = ans.replace(",", "")
    # If it contains any number, normalize to last number token.
    nums = _NUM_RE.findall(ans)
    if nums:
        return nums[-1]
    return ans.lower()


def compute_gsm8k_reward(completion_text: str, ground_truth_final: str) -> dict[str, float]:
    pred = normalize_answer(extract_final_answer_from_text(completion_text))
    gold = normalize_answer(ground_truth_final)
    correct = float(pred != "" and gold != "" and pred == gold)
    return {"reward": correct}

