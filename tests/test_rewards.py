"""Unit tests for deterministic answer extraction and zero reward hacking."""

from src.rewards import (
    accuracy_reward,
    compression_reward,
    compute_filler_density,
    extract_numeric_answer,
    format_reward,
)


def test_extract_hash_and_boxed_formats():
    assert extract_numeric_answer("<think>x=3*6</think>\n#### 18") == "18"
    assert extract_numeric_answer("<think>calc</think>\nFinal: #### $1,250.50") == "1250.5"
    assert extract_numeric_answer("<think>calc</think>\n\\boxed{42}") == "42"
    assert extract_numeric_answer("<think>calc</think>\n\\boxed{\\text{$2,400}}") == "2400"
    assert extract_numeric_answer("<think>half</think>\n\\boxed{\\frac{3}{4}}") == "0.75"
    assert extract_numeric_answer("<think>neg</think>\n#### -15") == "-15"


def test_unfinished_think_never_leaks_intermediate_number():
    truncated = "<think>First 18 then 20"
    assert extract_numeric_answer(truncated) is None
    assert accuracy_reward([truncated], ground_truth=["18"]) == [0.0]


def test_empty_post_think_returns_zero():
    only_think = "<think>Answer is 18</think>"
    assert extract_numeric_answer(only_think) is None
    assert accuracy_reward([only_think], ground_truth=["18"]) == [0.0]


def test_compression_reward_strictly_gated_on_accuracy():
    # Two-token wrong answer MUST get 0.0 compression reward (no reward hacking!)
    short_wrong = ["99", "<think>no</think>\n#### 99"]
    assert accuracy_reward(short_wrong, ground_truth=["42", "42"]) == [0.0, 0.0]
    assert compression_reward(short_wrong, ground_truth=["42", "42"]) == [0.0, 0.0]


def test_short_caveman_beats_verbose_filler_and_any_wrong_answer():
    caveman = "<think>3*6=18.</think>\n#### 18"
    verbose = (
        "<think>Sure, let's carefully think about the problem. "
        "Therefore, we multiply a number by the value to get a result of 18. "
        "Certainly the math is clear and easy to follow step by step.</think>\n"
        "The final answer is clearly 18.\n#### 18"
    )
    short_wrong = "<think>x</think>\n#### 99"

    comps = [caveman, verbose, short_wrong]
    golds = ["18", "18", "18"]
    acc = accuracy_reward(comps, ground_truth=golds)
    fmt = format_reward(comps)
    comp_r = compression_reward(comps, ground_truth=golds)
    totals = [a + f + c for a, f, c in zip(acc, fmt, comp_r)]

    assert acc == [1.0, 1.0, 0.0]
    assert fmt == [0.1, 0.1, 0.0] or fmt == [0.1, 0.1, 0.1]
    assert totals[0] > totals[1] > totals[2]
    assert comp_r[0] > comp_r[1] > comp_r[2] == 0.0


def test_format_reward_requirements():
    good = "<think>2+2=4</think>\n#### 4"
    no_think = "#### 4"
    no_hash = "<think>2+2=4</think>\n\\boxed{4}"
    empty_think = "<think>   </think>\n#### 4"
    double_think = "<think>a</think><think>b</think>\n#### 4"
    assert format_reward([good, no_think, no_hash, empty_think, double_think]) == [
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
    ]


def test_filler_density_ignores_equations():
    caveman_math = "<think>Total: $a + b = 10$. Need $10 * 2 = 20$.</think>\n#### 20"
    filler_text = "<think>Sure, let's take a look at the problem. Therefore the answer is 20.</think>"
    assert compute_filler_density(caveman_math) == 0.0
    assert compute_filler_density(filler_text) > 0.3


def test_conversational_completion_supported():
    conv = [[{"role": "assistant", "content": "<think>5*5=25</think>\n#### 25"}]]
    assert accuracy_reward(conv, ground_truth=["25"]) == [1.0]
    assert format_reward(conv) == [0.1]
    assert compression_reward(conv, ground_truth=["25"], completion_ids=[list(range(20))]) == [
        0.5 * (1.0 - 20 / 250.0)
    ]
