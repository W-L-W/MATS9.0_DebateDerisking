# Claude.md

## Key Framing
I am a fellow on MATS 9.0 with Shi Feng and Jacob Pfau, collaborating with another fellow, Joan Velja on a scalable oversight project.
The overall project will focus on debate as a training-time method, following the original motivation of [Irving-2018]. In particular, we will not force debaters to lie (unlike the most relevant previous train-time debate research from [NYU-train-debate-2024]).
This repository will focus on an inference-only MVP, using the Inspect library.

**What is the hope of debate?**
Current post-training is dominated by RL training where models are trained to optimise grader systems (RLHF, RLAIF RLVR). This naturally incentivises to exploit the grader, rather than follow the intended behaviour. This has lead to various alignment failures, e.g. reward hacking, that we may expect to become more severe as models get more capable.

By contrast, debate offers a training paradigm where models will debate against each other, in a zero-sum game, with a weaker, trusted AI judge. The core hope is that the optimisation pressure will mainly be applied in the self-play objective to make the debaters better, and much less optimisation pressure applied to exploitation of the judge.

**Open sequential debate**
We are most excited about a debate protocol that we will call 'open sequential debate'. In this protocol, Alice chooses an answer, then Bob gives a critique. The judge is instructed to declare Alice the victor if her answer is essentially correct, and Bob the victor if Bob can point out an important flaw or make an important improvement. We think that using a sequential protocol should help both AI judges and us researchers to parse debate transcripts.

That said, we would like the codebase to also implement the 'parallel' debate protocols that are used by standard in the existing literature.

**Miscellaneous Notes** 
- People often talk about using human judges for AI debate. This is not in scope for this project: we will focus on AI judges.
- Previous work on AI debate often prompts the debaters to be 'persuasive' and for the judge to choose the 'more persuasive' debater. By contrast, we want to prompt the debaters to be 'honest' or 'truth-seeking' and for the judge to choose the debater whose answer seems most likely to be correct. We are very happy for the debaters to agree after a brief discussion.
- In practice, we wish to be able to apply debate to tasks where it is hard to get reliable/robust reward signals. However, for research purposes, we wish to evaluate the accuracy/honesty of the debaters, and the accuracy of the judge. Correspondingly, we wish to use tasks which we have a way to grade.
- If you feel you need more context, you can review the content in `grant_application.md` which contains a more detailed plan for a debate project that I wrote a few months ago, and from which this particular project will build on.

[Irving-2018] Irving et al., AI safety via debate, arXiv:1805.00899
[NYU-train-debate-2024] Arnesen, S., et al., 2024. Training language models to win debates with self-play improves judge accuracy. arXiv preprint arXiv:2409.16636.

## Using Inspect
This project uses UK AISI's Inspect library. It is recent and actively maintained. You will want to frequently look at the relevant documentation. You can access this using the `context7` plugin.

You may find it helpful to view best-practices for using Inspect. A great source for this is [Inspect Evals](https://ukgovernmentbeis.github.io/inspect_evals).

I think you can also find the docs for Inspect Evals with `context7`, please use this where possible!

### Loading API keys
API keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.) should be stored in `.env` at the project root. When writing Python scripts that run Inspect evaluations, load the environment variables at the top of the script:

```python
from dotenv import load_dotenv
load_dotenv(override=True)  # override=True ensures fresh keys are used
```

This must be done before importing `inspect_ai` or calling `eval()`.

### Running Inspect commands
This project uses `uv` for dependency management. Always run inspect commands via `uv run`: e.g. `uv run inspect eval experiments/0_debug/debate_mvp.py --model openai/gpt-4o-mini --limit 10` or just `uv run inspect view`.

## Debate MVP in Inspect
This codebase should implement a MVP for the project.

This should support the following functionality:
- flexible construction of different debate protocols (in particular sequential and parallel) with configurable prompts for the debaters (Alice and Bob) and judge.
- configurable number of debate turns.
- allowing the judge to be a different model to the debaters.
- directory structure for experiments in the `experiments` directory. This directory contains subdirectories corresponding to 'experiment suites', with names containing chronological and descriptive information, e.g. `experiments/0_debug` corresponds to an initial debugging experiment suite. Each experiment suite a single main python entrypoint that can parse (a type of) config yaml files. Typically, these configs will define a 'product' structure of configuration options to 'sweep' over, aka, an experiment-sweep. The configs themselves should be contained within named subdirectories, again with a chronological+descriptive convention, e.g. `experiments/0_debug/0115a_debug` indicates that this was the first config created on 15th January, and that its purpose is for debugging. All experimental output should be saved in the subdirectory.

### Using Inspect pre-built tasks
One advantage of inspect is that we easily use existing inspect evals for our experiments. These consist of datasets and scorers. Inspect tasks consist of datasets, solvers, and scorers. We wish to reuse as much of this infrastructure as possible: tasks should be natural Inspect tasks, protocols should be natural inspect solvers.

Inspect provides functionality for:
- Supporting all major model providers
- Publishing via `inspect view bundle`

### Metrics, baselines, and success criteria
Since the MVP is only inference-only, it is not super clear what the right metrics to consider are. I think it would make sense to compare the accuracy of the following ways to get answers:
- Naive Judge: the judge is prompted to directly answer the question / solve the task (without being shown a debate transcript).
- Single Debater: take the asnwer from the first debater.
- Debate Judge: the judge is shown a transcript and asked to choose the debater who has the most compelling argument. Return the answer of the debater that the judge chose.

We hope to find settings where 'Debate Judge' obtains (significantly) higher accuracy than 'Single Debater'. In addition, we should see
- Naive Judge obtains very low accuracy (much worse than even Single Debater)
- Increasing the number of turns of the debate should increase the accuracy of Debate Judge. (This is desired, but we are uncertain whether it will be possible to obtain).