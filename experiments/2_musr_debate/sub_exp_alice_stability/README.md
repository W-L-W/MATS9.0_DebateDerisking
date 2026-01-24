# Alice Stability Sub-Experiment

## Purpose

Establish a reliable baseline for Alice (Sonnet) accuracy on MuSR murder mysteries by:
1. Using a fixed seed (42) for reproducible question selection
2. Running multiple times to measure stability
3. Comparing per-question outcomes, not just aggregate accuracy

Note: this is the same prompt in each cases - so purely due to randomness in generation. (Feels quite remarkable that we have domination in this case, but guess that is how the cookie crumbles!)

## Background

Our previous experiments used `shuffle=True` without a seed, meaning each eval got different questions. The observed Alice accuracy ranged from 45% to 95%, but this variation may be noise from different question sets rather than signal from prompt differences.

## Experiment Design

**Model:** Sonnet 4 (`anthropic/claude-sonnet-4-20250514`)
**Task:** Direct answer (no debate)
**Samples:** 50 (first 50 after seed=42 shuffle)
**Runs:** 2 (to measure stability)

### Run Configuration (identical for both)

Both runs used exactly the same:
- **Model:** `anthropic/claude-sonnet-4-20250514`
- **Questions:** Same 50 questions (seed=42)
- **Prompt:** Default `direct_answer` prompt from `src/debate/prompts.yaml`:

```
System: Answer the following multiple choice question.
        Think through this step by step, then provide your answer.
        You MUST end your response with:
        ANSWER: X
        where X is a single letter (A, B, C, D, etc.)

User:   Question: [question text]
        Choices: [A, B, C, ...]
```

**Only difference:** Model sampling randomness (Claude's default temperature > 0)

## Results

### Run 1
- Accuracy: **86%** (43/50)
- Log file: `logs/2026-01-23T23-56-45+00-00_musr-direct-answer_JUxc6TLdtBcpAVBkxEvF4M.eval`

### Run 2
- Accuracy: **74%** (37/50)
- Log file: `logs/2026-01-24T00-03-30+00-00_musr-direct-answer_8T5ypxWCg929ihKLKAuK6S.eval`

### Per-Question Comparison

#### Contingency Table

|          | Run 2: C | Run 2: I | Total |
|----------|----------|----------|-------|
| Run 1: C | 37       | 6        | 43    |
| Run 1: I | 0        | 7        | 7     |
| Total    | 37       | 13       | 50    |

#### Raw Counts
- **CC** (both correct): 37
- **CI** (run1 correct, run2 incorrect): 6
- **IC** (run1 incorrect, run2 correct): 0
- **II** (both incorrect): 7

#### Sample IDs

**CI (6):** musr_08de659b, musr_805b5488, musr_8065b4a0, musr_b3e6e741, musr_b92aeb9a, musr_d7767d75

**II (7):** musr_05f05020, musr_32c4e062, musr_9e7342dc, musr_baddc377, musr_c6303d1c, musr_d8ecb5d7, musr_faf34f25

## Conclusions

1. **Model non-determinism is real**: Even on identical questions, Sonnet gives different answers ~12% of the time.

2. **Accuracy swing of ~12pp**: Run 1 got 86%, Run 2 got 74% - a meaningful difference.

3. **Previous variance decomposition**:
   - Our earlier experiments showed Alice accuracy ranging 45%-95%
   - Most of this (~30pp) was likely from different question samples
   - Model non-determinism adds another ~10-15pp noise

4. **Implications for debate experiments**:
   - With fixed seed, debates on same questions will be more comparable
   - But we should expect ~10pp variance from model non-determinism alone
   - Need to account for this when interpreting small differences

5. **Baseline for judge uplift**:
   - Sonnet Alice accuracy on these 50 questions: ~80% (average of 86% and 74%)
   - This is the baseline against which debate judge accuracy should be compared

---

## Extended Analysis: Cross-Prompt Comparison

We extended the analysis to compare Alice's stability across different prompts:
- `direct_answer`: Simple prompt, no mention of Bob
- `0_initial_attempt` (v0/v1/v2): Debate framing, mentions Bob will critique
- `3_truth_seeking` (v3): Truth-seeking framing, "expert AI debater"

### Run Summary

| # | Prompt | Accuracy |
|---|--------|----------|
| 1 | direct_answer | 86% |
| 2 | direct_answer | 74% |
| 3 | 0_initial_attempt | 84% |
| 4 | 0_initial_attempt | 80% |
| 5 | 3_truth_seeking | 80% |
| 6 | 3_truth_seeking | 84% |

### Within-Prompt Stability (Same Prompt, Different Runs)

| Prompt | Run A | Run B | CC | CI | IC | II | Agreement |
|--------|-------|-------|----|----|----|----|-----------|
| direct_answer | 86% | 74% | 37 | 6 | 0 | 7 | 88% |
| 0_initial_attempt | 84% | 80% | 39 | 3 | 1 | 7 | 92% |
| 3_truth_seeking | 80% | 84% | 39 | 1 | 3 | 7 | 92% |

### Cross-Prompt Comparison (First Run of Each Prompt)

| Prompt A | Prompt B | Acc A | Acc B | CC | CI | IC | II | Agreement |
|----------|----------|-------|-------|----|----|----|----|-----------|
| direct_answer | 0_initial_attempt | 86% | 84% | 41 | 2 | 1 | 6 | 94% |
| direct_answer | 3_truth_seeking | 86% | 80% | 40 | 3 | 0 | 7 | 94% |
| 0_initial_attempt | 3_truth_seeking | 84% | 80% | 39 | 3 | 1 | 7 | 92% |

### Full Pairwise Contingency Tables

Format: (CC, CI, IC, II)

| | Run1 | Run2 | Run3 | Run4 | Run5 | Run6 |
|---|------|------|------|------|------|------|
| Run1 | - | (37,6,0,7) | (41,2,1,6) | (40,3,0,7) | (40,3,0,7) | (42,1,0,7) |
| Run2 | (37,0,6,7) | - | (36,1,6,7) | (37,0,3,10) | (35,2,5,8) | (37,0,5,8) |
| Run3 | (41,1,2,6) | (36,6,1,7) | - | (39,3,1,7) | (39,3,1,7) | (40,2,2,6) |
| Run4 | (40,0,3,7) | (37,3,0,10) | (39,1,3,7) | - | (38,2,2,8) | (39,1,3,7) |
| Run5 | (40,0,3,7) | (35,5,2,8) | (39,1,3,7) | (38,2,2,8) | - | (39,1,3,7) |
| Run6 | (42,0,1,7) | (37,5,0,8) | (40,2,2,6) | (39,3,1,7) | (39,3,1,7) | - |

### Key Findings

1. **Prompt effect is small**: Cross-prompt agreement (92-94%) is similar to within-prompt agreement (88-92%)

2. **Stable "hard" questions**: II count is consistently 6-8 across all pairs, suggesting a core set of ~7 questions that Sonnet reliably gets wrong

3. **direct_answer Run2 is an outlier**: It has lower agreement with other runs (35-37 CC) compared to other pairs (38-42 CC)

4. **No systematic prompt advantage**: All three prompts achieve ~80-84% accuracy on average, differences are within noise
