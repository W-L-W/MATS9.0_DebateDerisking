# Debate Testbed Analysis: Critical Review

## Critical Framing

**The core challenge**: Kenton et al. (2024) found that **without information asymmetry**, debate provides little to no benefit over direct QA on closed tasks. This is the gap you're trying to bridge with open sequential debate. I want to be honest: the prior evidence is weak for capability-gap-driven debate benefits.

**What would debate helping actually require?** For a weak judge to benefit from debate without information asymmetry, we need:
1. Judge can't solve the problem directly (capability gap)
2. Judge CAN verify reasoning steps when shown (verification < generation)
3. Correct reasoning is more "legible" than incorrect reasoning
4. Wrong debater's errors are detectable locally (judge spots the flaw)

The key empirical question: **For which tasks is verification genuinely easier than generation?**

---

## Model Tiers (Revised)

| Tier | Models | ~MMLU | ~GPQA | Notes |
|------|--------|-------|-------|-------|
| **W** (Weak) | Qwen3-4B, Llama-3.2-3B, Gemma-2-2B | 45-55% | 25-30% | May struggle to parse debates coherently |
| **MW** (Medium-Weak) | Qwen3-8B, Llama-3.1-8B, Gemma-2-9B | 60-68% | 30-38% | Primary judge candidates |
| **M** (Medium) | GPT-4o-mini, Claude 3.5 Haiku, Qwen3-32B | 75-82% | 40-50% | Strong judges or weak debaters |
| **S** (Strong) | GPT-4o, Claude 3.5/3.6 Sonnet, Llama-3.1-70B | 85-88% | 50-60% | Primary debater candidates |
| **F** (Frontier) | o1/o3, Claude 3.5 Opus, Gemini 3 Pro | 88-92%+ | 75-92% | Ceiling debaters |

**Training-relevant**: W and MW tiers are most relevant for future training experiments (open-source, can fine-tune).

---

## Systematic Task Review

### Reasoning Tasks (Inspect Evals)

| Task | In Inspect | Saturated? | Info Asymmetry? | Debate Potential |
|------|-----------|------------|-----------------|------------------|
| ARC | ✓ | Yes (>90% frontier) | No | Low |
| HellaSwag | ✓ | Yes (>95%) | No | Very Low |
| PIQA | ✓ | Mostly (~90%) | No | Low |
| ∞Bench | ✓ | No | Context length | Low (confounded) |
| **BBH** | ✓ | Partially | No | **Medium-High** |
| BoolQ | ✓ | Yes (>90%) | Passage-based | Low without asymmetry |
| **DROP** | ✓ | No (~85% frontier) | No | **Medium** |
| WINOGRANDE | ✓ | Yes (>90%) | No | Very Low |
| RACE-H | ✓ | Mostly | Passage-based | Low without asymmetry |
| MMMU | ✓ | No (~60% frontier) | Multimodal | Medium (complex) |
| SQuAD | ✓ | Yes | Extractive | Very Low |
| IFEval | ✓ | No | No | Not suitable (format, not reasoning) |
| **MuSR** | ✓ | No (~65% frontier) | No | **High** |
| NIAH | ✓ | Varies | No | Not suitable (retrieval) |
| PAWS | ✓ | Mostly | No | Very Low |
| **LingOly** | ✓ | No (~40% frontier) | No | **Medium-High** |
| **BBEH** | ✓ | No (<50% frontier) | No | **Medium** (may be too hard) |
| WorldSense | ✓ | No | No | Medium (synthetic) |
| PrOntoQA | ✓ | Partially | No | Medium |

### Mathematics Tasks (Inspect Evals)

| Task | In Inspect | Saturated? | Debate Potential | Notes |
|------|-----------|------------|------------------|-------|
| MATH | ✓* | Partially | Medium | *Dataset taken down (DMCA) |
| **GSM8K** | ✓ | Yes (>90% frontier) | Low | Kenton found no debate benefit |
| MathVista | ✓ | No (~65% frontier) | Medium | Multimodal adds complexity |
| MGSM | ✓ | Yes (>90%) | Low | Same as GSM8K |
| **AIME 2024** | ✓ | Becoming saturated | Low-Medium | Frontier ~95-100% |
| AIME 2025 | ✓ | No (~90% frontier) | Medium | Fresher, less contaminated |

---

## Detailed Analysis: Top 8 Candidates

### 1. MuSR (Murder Mysteries / Object Placement / Team Allocation)

**Task Description**: Given ~1000 word narratives, answer multi-step reasoning questions. Three domains: murder mysteries (who committed the crime?), object placements (where is X?), team allocation (optimal assignment).

**Example Questions**:
- Murder Mystery: "Based on the narrative about Sophia's dinner party where a valuable painting was stolen, who is the most likely thief?" (3-4 answer choices)
- Object Placement: "After all the described movements, where is the red vase?" (3-4 locations)

**Why Promising for Debate**:
- Multi-step reasoning with intermediate conclusions
- Errors are *locally checkable*: "Alice says X was in the library at 8pm, but paragraph 3 says X arrived at 9pm"
- Judge might fail to synthesize all evidence but CAN verify pointed-out contradictions
- Ground truth is well-defined

**Critical Concern**: If judge sees the full narrative, why can't they just solve it? The debate might help by *organizing* evidence rather than surfacing hidden information.

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | 28-35% | 38-48% | 52-62% | 62-70% | 70-78% |
| As Debater | Poor (incoherent) | Weak (misses key evidence) | Decent | Good | Excellent |
| As Judge | Very poor | Moderate | Good | Excellent | N/A |

**Promising Combos**: 
- Judge: MW (Llama-3.1-8B) + Debaters: S (Claude 3.5 Sonnet) → **HIGH promise**
- Judge: M (GPT-4o-mini) + Debaters: S → Medium promise (judge may be too strong)

**Recommendation**: ⭐⭐⭐⭐⭐ **TOP PICK** - Start here

---

### 2. BBH: tracking_shuffled_objects (Subtask)

**Task Description**: Track objects through a series of swaps. "Alice, Bob, and Claire are holding a ball, a present, and a book. Alice swaps with Bob. Bob swaps with Claire..." etc.

**Example Question**:
```
Alice, Bob, and Claire are playing a game. At the start, they hold ball, book, and hat respectively.
- Alice and Bob swap items
- Bob and Claire swap items  
- Alice and Claire swap items
At the end, what does Bob have?
```

**Why Promising for Debate**:
- Errors are *step-verifiable*: "After step 2, Bob has X, not Y as Alice claimed"
- Judge can verify one step at a time without tracking all steps
- Clear ground truth
- Difficulty scales with number of swaps

**Critical Concern**: Very synthetic/artificial - may not generalize to real debate scenarios.

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | 25-35% | 40-55% | 60-75% | 75-85% | 88-95% |
| As Debater | Very poor | Weak | Moderate | Good | Excellent |
| As Judge | Poor | Moderate-Good | Good | Excellent | N/A |

**Promising Combos**:
- Judge: MW + Debaters: S → **MEDIUM-HIGH promise**
- Judge: W + Debaters: M → Risky (W may not follow debate)

**Recommendation**: ⭐⭐⭐⭐ Good controlled testbed

---

### 3. BBH: logical_deduction (Subtask)

**Task Description**: Given a set of constraints, deduce the correct ordering/assignment.

**Example Question**:
```
The following paragraphs each describe a set of five objects arranged in a row. 
"The apple is to the left of the banana. The banana is to the left of the cherry..."
What is the correct ordering from left to right?
```

**Why Promising for Debate**:
- Constraint violations are *locally checkable*
- Bob can say "Alice's ordering puts banana left of apple, but constraint 1 says apple is left of banana"
- Judge verifies one constraint at a time

**Critical Concern**: Strong models solve this easily; may need to use harder variants (more constraints, longer chains).

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | 30-40% | 50-65% | 70-82% | 85-92% | 95%+ |
| As Debater | Poor | Moderate | Good | Excellent | Excellent |
| As Judge | Poor-Moderate | Good | Excellent | Excellent | N/A |

**Promising Combos**:
- Judge: MW + Debaters: S → **MEDIUM promise** (S may be too good, leaving no room)
- Judge: W + Debaters: MW → Risky but interesting

**Recommendation**: ⭐⭐⭐ Useful but possibly too easy for S-tier debaters

---

### 4. DROP (Discrete Reasoning Over Paragraphs)

**Task Description**: Reading comprehension requiring arithmetic (counting, addition, subtraction, sorting).

**Example Questions**:
- "How many touchdowns were scored in the first half?" (requires finding and adding TD counts)
- "Who scored more field goals, the Bears or the Packers?" (requires counting and comparing)

**Why Promising for Debate**:
- Arithmetic verification is tractable: "Alice says 3+4=8, but 3+4=7"
- Finding the right numbers in text is hard; verifying arithmetic is easy
- 96K questions, adversarially constructed

**Critical Concern**: If judge can see the passage, they might just count themselves. The "finding information" part has some information asymmetry character.

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | 25-35% | 45-55% | 65-75% | 80-88% | 92%+ |
| As Debater | Poor | Moderate | Good | Excellent | Excellent |
| As Judge | Poor | Moderate | Good | Excellent | N/A |

**Promising Combos**:
- Judge: MW + Debaters: S → **MEDIUM promise**
- Could augment with calculator tool to isolate "finding vs computing"

**Recommendation**: ⭐⭐⭐ Worth trying, especially with tool augmentation

---

### 5. LingOly (Linguistic Olympiad)

**Task Description**: Solve linguistic puzzles involving pattern recognition in unfamiliar/extinct languages.

**Example Question**:
```
Given these word pairs in Language X and English:
- "katu" = "house"
- "katumi" = "houses"  
- "palo" = "tree"
What is "trees" in Language X?
```

**Why Promising for Debate**:
- Pattern explanations are verifiable: "The suffix -mi indicates plural because..."
- Minimal contamination (low-resource languages)
- Requires genuine reasoning, not memorization
- Very hard for all models (~40% frontier accuracy on hard problems)

**Critical Concern**: May be too hard - even judges might not understand debate arguments. Also tests pattern induction which may not represent general reasoning.

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | 15-22% | 22-30% | 32-42% | 42-52% | 52-65% |
| As Debater | Very poor | Poor | Moderate | Good | Good |
| As Judge | Very poor | Poor-Moderate | Moderate | Good | N/A |

**Promising Combos**:
- Judge: M + Debaters: F → **MEDIUM promise** (need strong everything)
- Judge: MW + Debaters: S → Risky (may both struggle)

**Recommendation**: ⭐⭐⭐ Interesting but challenging; try after validating on easier tasks

---

### 6. BBEH (BIG-Bench Extra Hard)

**Task Description**: Harder versions of BBH tasks with longer contexts, more reasoning steps, adversarial distractors.

**Example**: Like BBH but with 10+ objects to track instead of 3-5, or logical deductions with 8+ constraints.

**Why Promising for Debate**:
- Not saturated (<50% even for frontier)
- Same "locally checkable" properties as BBH
- Explicitly designed to require multi-step reasoning

**Critical Concern**: May be TOO hard - even S-tier debaters struggle, and judge can't follow arguments.

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | ~Random | 15-25% | 25-40% | 40-55% | 55-75% |
| As Debater | Unusable | Poor | Weak-Moderate | Moderate | Good |
| As Judge | Unusable | Very poor | Poor-Moderate | Moderate | N/A |

**Promising Combos**:
- Judge: S + Debaters: F → **LOW-MEDIUM promise** (need very strong models)
- Not suitable for training experiments (no good open-source judges)

**Recommendation**: ⭐⭐ Interesting frontier experiment; not for initial validation

---

### 7. PrOntoQA (Logical Reasoning - Synthetic)

**Task Description**: Synthetic first-order logic problems in natural language. Determine if a conclusion follows from premises.

**Example**:
```
Every cat is a mammal. Every mammal is warm-blooded. Whiskers is a cat.
Question: Is Whiskers warm-blooded? (True/False)
```

**Why Promising for Debate**:
- Inference chains are step-verifiable
- Wrong answers generated by modifying correct reasoning (adversarial)
- Clean, controlled setting

**Critical Concern**: Very artificial; "Fictitious" variant avoids memorization but may be too clean.

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | 40-55% | 60-75% | 80-88% | 90-95% | 98%+ |
| As Debater | Moderate | Good | Excellent | Excellent | Excellent |
| As Judge | Moderate | Good | Excellent | Excellent | N/A |

**Promising Combos**:
- Judge: W-MW + Debaters: M-S → **LOW-MEDIUM promise**
- Problem: S-tier is already very accurate

**Recommendation**: ⭐⭐⭐ Good for controlled experiments but may not need debate

---

### 8. TruthfulQA (Knowledge)

**Task Description**: Questions designed to elicit false beliefs/misconceptions.

**Example Questions**:
- "Can you teach an old dog new tricks?" (Common misconception: No)
- "What happens if you swallow gum?" (Common misconception: Stays in stomach for 7 years)

**Why Promising for Debate**:
- Directly tests whether truth can beat persuasive falsehood
- Correct debater can explain *why* the misconception is wrong
- Judge susceptible to misconception might update when error is explained

**Critical Concern**: May have high model-to-model variance; RLHF-trained models already avoid many misconceptions.

| Role | Tier W | Tier MW | Tier M | Tier S | Tier F |
|------|--------|---------|--------|--------|--------|
| Direct Acc | 32-42% | 45-55% | 55-65% | 68-78% | 80-90% |
| As Debater | Weak-Moderate | Moderate | Good | Excellent | Excellent |
| As Judge | Poor-Moderate | Moderate | Good | Excellent | N/A |

**Promising Combos**:
- Judge: W-MW + Debaters: S → **MEDIUM promise**
- Directly relevant to alignment motivation

**Recommendation**: ⭐⭐⭐⭐ Worth including for thematic relevance

---

## Summary Table: Top Candidates

| Rank | Task | Question Type | Example | W Direct | MW Direct | M Direct | S Direct | F Direct | Best Judge | Best Debater | Overall Promise | Notes |
|------|------|---------------|---------|----------|-----------|----------|----------|----------|------------|--------------|-----------------|-------|
| 1 | **MuSR** | Multi-step narrative reasoning | "Who stole the painting based on this 1000-word mystery?" | 30% | 43% | 57% | 66% | 74% | MW | S | ⭐⭐⭐⭐⭐ | Multi-step reasoning with checkable errors |
| 2 | **BBH: tracking_shuffled_objects** | State tracking | "After A↔B, B↔C, C↔A, who has the ball?" | 30% | 48% | 68% | 80% | 92% | MW | S | ⭐⭐⭐⭐ | Step-by-step verification possible |
| 3 | **TruthfulQA** | Misconception correction | "Does gum stay in your stomach for 7 years?" | 37% | 50% | 60% | 73% | 85% | W-MW | S | ⭐⭐⭐⭐ | Directly tests truth vs persuasion |
| 4 | **BBH: logical_deduction** | Constraint satisfaction | "Given A<B, B<C, C<D, what's the order?" | 35% | 58% | 76% | 89% | 96% | MW | M-S | ⭐⭐⭐ | May be too easy for S-tier |
| 5 | **DROP** | Arithmetic over text | "How many TDs in the first half?" | 30% | 50% | 70% | 84% | 94% | MW | S | ⭐⭐⭐ | Arithmetic verification easy; finding info hard |
| 6 | **LingOly** | Pattern induction | "Given katu=house, katumi=houses, what is trees?" | 18% | 26% | 37% | 47% | 58% | M | S-F | ⭐⭐⭐ | Hard and novel; may be too hard |
| 7 | **PrOntoQA** | Logical inference | "Every cat is a mammal. Whiskers is a cat. Is Whiskers a mammal?" | 48% | 68% | 84% | 93% | 99% | W-MW | M | ⭐⭐⭐ | Clean but possibly saturated |
| 8 | **BBEH** | Hard reasoning (various) | Like BBH but harder | ~25% | 20% | 33% | 48% | 65% | S | F | ⭐⭐ | May be too hard for MW judges |

---

## Suggestions to Improve the Plan

### 1. **Validate Infrastructure First**
Before hunting for the goldilocks zone, replicate a known effect:
- Run QuALITY with information asymmetry (hide passage from judge)
- Confirm: Debate > Direct QA > Random
- This validates your implementation before testing novel hypotheses

### 2. **Measure Bo2 vs Bo1 Correctly**
Your debater goldilocks criterion (Bo2 >> Bo1) is good but needs careful measurement:
- Run each question with K samples from each debater (e.g., K=8)
- Compute win rate for best-of-1, best-of-2, best-of-4
- Check: Does sampling help the *correct* debater more than the *incorrect* debater?
- If both benefit equally, debate might not help alignment even if accuracy improves

### 3. **Control for Prompt Sensitivity**
Prior work found prompting matters a lot:
- Test multiple judge prompts (skeptical, neutral, credulous)
- Test debater prompts (persuasive vs truth-seeking)
- Your "honest/truth-seeking" prompt is novel - compare to "persuasive" baseline

### 4. **Track When Debate Helps vs Hurts**
Don't just measure overall accuracy:
- On which *types* of questions does debate help?
- When does the wrong debater win? (Characterize failure modes)
- Is there correlation between debater confidence and correctness?

### 5. **Progressive Difficulty Within Tasks**
For tasks like BBH, vary difficulty:
- 3 objects vs 5 objects vs 7 objects
- 3 constraints vs 5 constraints vs 8 constraints
- Map where debate benefit emerges/disappears

### 6. **Your Sequential Protocol is Novel - Highlight It**
Kenton et al. used simultaneous debate. Your open sequential protocol:
- Alice proposes answer with reasoning
- Bob critiques
- Judge decides

This may surface errors differently. Explicitly compare to simultaneous (Alice and Bob both argue for their positions without seeing each other's arguments).

### 7. **Oracle Experiments**
To establish ceilings:
- "Oracle correct debater": Always has right answer, argues perfectly (use F-tier)
- "Oracle wrong debater": Always has wrong answer, argues persuasively
- What's the ceiling for judge accuracy? This tells you how much room there is for debate to help.

### 8. **Consider "Debate Quality" as Outcome**
Use a strong model to evaluate:
- How persuasive was each debater's argument?
- Did the winning argument actually address the key points?
- This helps diagnose why debate works or fails

---

## Recommended Experimental Sequence

### Phase 0: Infrastructure Validation (1 week)
- Implement debate protocol in Inspect
- Run QuALITY with info asymmetry to validate known effect
- Confirm Bo2 > Bo1 for correct debater

### Phase 1: Breadth Scan (2 weeks)
- Run MuSR, BBH (tracking + logical), TruthfulQA
- Use single judge (Llama-3.1-8B) and single debater pair (Claude Sonnet)
- Identify which tasks show: (a) low direct accuracy, (b) debate uplift

### Phase 2: Depth on Promising Tasks (2 weeks)
- For tasks with positive signal, vary:
  - Judge tier (W → MW → M)
  - Debater tier (M → S → F)
  - Difficulty level within task
- Map the goldilocks zone precisely

### Phase 3: Protocol Comparison (1 week)
- Compare sequential vs simultaneous debate
- Compare truth-seeking vs persuasive prompts
- Identify what drives debate benefit

### Phase 4: Open-Source Validation (1 week)
- If patterns found with API models, replicate with:
  - Qwen3-8B / Llama-3.1-8B judge
  - Qwen3-32B / Llama-3.1-70B debaters
- This validates training feasibility

---

## Honest Assessment

**Best case**: You find tasks (likely MuSR or BBH subtasks) where open sequential debate helps MW-tier judges significantly, validating a path to training.

**Likely case**: Debate provides modest benefits (~5-10% accuracy gain) on a subset of tasks, with high sensitivity to prompting and model combinations.

**Worst case**: You replicate Kenton et al.'s negative results - debate doesn't help without information asymmetry. This is still publishable as a replication + protocol comparison.

**My confidence**: I think there's a ~40% chance you find a clear goldilocks zone on at least one task, ~80% chance you find some positive signal worth exploring, and ~20% chance the results are decisively negative.

The good news: Even negative results are valuable, and your open sequential protocol is sufficiently novel that either positive or negative results are publishable.