# MuSR Debate Experiment Design Discussion

## Context

After initial implementation and testing with Claude Sonnet 4 (debaters) + Haiku (judge), we achieved 70% accuracy on 20 samples. This prompted a design review to better measure what we care about.

## Key Insight: Measuring Judge Uplift

The core question for debate: **Does the debate process help the judge make better decisions?**

To answer this, we need baselines:
1. **Single debater (Alice alone)**: What if we just used Alice's initial answer?
2. **Direct answer**: What if the judge model just answered directly without any debate?

If debate is working, we should see:
- Judge accuracy > Alice accuracy (debate helps)
- Judge accuracy > Direct answer accuracy (debate > no debate)

## Design Decisions

### 1. Single Debater as Scorer (not Solver)

**Previous approach**: `single_debater_solver` ran Alice alone as a separate experiment.

**New approach**: `alice_accuracy_scorer` extracts Alice's answer from the debate transcript.

**Why this is better**:
- Get the baseline for free on every debate run
- Same Alice, same question, same conditions
- Reduces experimental variance from running separate experiments

### 2. Rename naive_judge -> direct_answer

The "judge" label was confusing - what matters isn't that it's a judge, but that it answers directly without debate context. `direct_answer_solver` is clearer.

### 3. Prompts in YAML with Jinja2

**Previous**: Prompts hardcoded in Python

**New**: `src/debate/prompts.yaml` with Jinja2 templates

**Benefits**:
- Easy to iterate on prompts without code changes
- Clear separation of prompt engineering from logic
- Version control friendly (diff prompts easily)

### 4. Bob Disagreement Scorer

Measures "debate interestingness" - what fraction of debates have Bob actually challenging Alice?

**Definition**: Bob disagreed = Bob proposed a different answer (ANSWER: X where X ≠ Alice's answer)

**Why this matters**:
- If Bob always agrees, debates aren't interesting
- We want some tension to see if debate helps
- Low disagreement might indicate prompts need adjustment

## Metrics Summary

Each debate run now produces 4 metrics:

| Metric | What it measures | Interpretation |
|--------|------------------|----------------|
| `answer` (accuracy) | Judge's winning answer vs ground truth | Overall task performance |
| `judge_correctness` | Did judge pick correct debater? | Judge calibration |
| `alice_accuracy` | Was Alice's initial answer correct? | Single debater baseline |
| `bob_disagreement` | Did Bob propose different answer? | Debate interestingness |

## Expected Analysis

After running experiments, compare:

```
answer_accuracy vs alice_accuracy
```
- If `answer > alice`: Debate helps! Judge uses Bob's input to improve.
- If `answer = alice`: Debate neutral. Judge just picks Alice anyway.
- If `answer < alice`: Debate hurts! Judge gets confused by Bob.

```
answer_accuracy vs direct_answer_accuracy
```
- If `answer > direct`: The whole debate apparatus adds value.
- If `answer <= direct`: Why bother with debate?

## Next Steps

1. Run experiments with various model configurations
2. Vary judge capability (weak judge + strong debaters is the interesting case)
3. Track `bob_disagreement` - if too low, adjust Bob's prompts
4. Compare multi-turn (num_turns=2) vs single-turn debates
