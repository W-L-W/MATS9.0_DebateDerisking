# Research Statement

The primary question our research will address is “Could AI Debate be a practical scalable oversight protocol?”

Current LLMs seem fairly well aligned on tasks that humans or algorithms can judge quickly (e.g. typical use of chat-assistants, mathematical reasoning), but much less so beyond this; current models willingly assist in cybercrime, and can induce psychosis. One concern is that current post-training pipelines mostly consist of RL training with rewards administered by a (static) grading system, and RL training can encourage models to adversarially exploit these graders. Moreover, mis-specification in reward signals could incentivise deceptive behaviour, and current frontier models have displayed concerning reward hacking tendencies in both chat settings and agentic ones (e.g. sycophancy, modifying code unit tests).

AI debate has been proposed as a potential solution to provide effective supervision on hard-to-evaluate problems, which might incentivise truth-seeking behaviour, rather than grader-exploitation. Such behaviour is necessary for responsible deployment of AI in important situations, such as for automating AI safety research itself [4]. Though we expect frontier labs to conduct some work on such protocols internally, we suspect that public work will help advance the science of debate: lab researchers typically prioritise shorter-term research agendas and moving fast above rigour, while public research admits benefits of collaboration and scrutiny from a broader community. Public research will also help regulators to understand and evaluate the validity of any safety cases proposed by the labs based on debate techniques.

However, there is little existing empirical evidence that debate leads to truth-seeking behaviour, either at inference-time, or as a training procedure. Existing inference-only studies have been limited to multiple-choice QA tasks [2,3], and only found debate that debate improves over direct judge QA in tasks with information asymmetry. The most relevant prior work on debate-training suggested that training may improve judge accuracy [1], however, this only considered the binary-choice QA dataset QuALITY, and forces one model to lie in each debate. Moreover, analysis of debate transcripts and comparing results for multi-turn and single-turn debate suggests that these results may be due to confounding, from increased use of a quotation tool, rather than genuine debate dynamics.

We will address this gap in the literature by investigating debate inference and training on more open-ended tasks with real-world relevance, and without forcing models to lie. Additionally, we will check whether this training procedure causes the debating models to provide better initial answers, and not just improve judge accuracy.

[1] Arnesen, S., et al., 2024. Training language models to win debates with self-play improves judge accuracy. arXiv preprint arXiv:2409.16636.
[2] Kenton, Z., et al., 2024. On scalable oversight with weak LLMs judging strong LLMs. NeurIPS, 37, pp.75229-75276.
[3] Khan, A., et al., 2024. Debating with more persuasive LLMs leads to more truthful answers. arXiv:2402.06782.
[4] Buhl, M.D., et al., 2025. An alignment safety case sketch based on debate. arXiv:2505.03989.


# Longer-term Research Objectives

Our research has four main objectives:
- Build and/or curate a broad range of tasks on which to test debate (3-10 datasets, 20-500 datapoints each)
- Run inference-only debate experiments on these tasks and compare to appropriate baselines with equivalent token budget
- Run debate training experiments on tasks which showed signs of life in our inference-only experiments and investigate the extent to which training improves debater effectiveness and judge accuracy
- Gain insights into what kinds of debate structures (e.g. level of scaffolding, number of turns, cross-examination) incentivise honesty with current LLMs, and what aspects of tasks (e.g. concrete vs fuzzy ground truth, requiring careful reasoning vs good intuitions) are important to help debate training provide uplift and incentivise honesty

# Longer-term Research Approach
## Phase 1: Dataset curation and inference-only experiments
To begin with, we will adapt 3-10 existing datasets to form debate settings with known ground-truths, and build a pipeline to perform inference-only debate experiments. This allows us to cheaply iterate on our debate setup and task suite. Both debaters and judges will be LLMs. 

This phase is largely inspired by [1]. Their work observed that debate transcripts were difficult for the judge models to judge effectively. As such, we seek to extend in the following ways:
More capable models. We expect more capable models to lead to more meaningful debate dynamics. We will primarily use frontier open source models, since we seek to perform custom RL training on these models in Phase 2; these already outperform Gemini-1.5-Pro, the most powerful model used in [1]. We may also use proprietary models.
Limited judge model fine-tuning. As recommended for future work by [1] and done by [2].
Open sequential debate (no-one is forced to lie). We plan to start with an open sequential procedure where Alice chooses an answer, then Bob gives a critique. The judge is instructed to declare Alice the victor if her answer is essentially correct, and Bob the victor if Bob can point out an important flaw or make an important improvement. A sequential protocol should help both AI judges and us researchers to parse debate transcripts.
Structures to promote honesty. System prompts in [1] instructed debaters to be persuasive; by contrast we will iterate on system prompts that encourage truth-seeking. We also hope to explore scaffolding approaches, e.g. for cross-examination.
Open-ended task distributions. Our starting point will be to implement versions of the QA tasks from [Zac], but where models are allowed to generate open-form answers to the questions. We then seek to curate further datasets which are open-ended and reliably scorable. Some datasets will reflect settings where we have particular reason to expect debate uplift, e.g.if there is an appealing answer with a subtle flaw. We also particularly seek settings which require less context tokens than QuALITY, and might allow small models to display meaningful debate dynamics. We will use frontier LLMs to help where appropriate. See Data Sources and Collection for further details.

## Phase 2: Training experiments
The core aim of our project is to investigate train-time properties of debate. This will require running RL experiments, which are significantly more expensive to run than inference-only experiments, in both engineer time and compute.
Target methodology: a training procedure that mimics with the rewards: (+1, -1) for Alice and Bob respectively if Alice is judged to win the debate, (-1, +1) if Bob is judged to win, and (0, 0) if it is judged a draw.
 
Infrastructure: The natural way to do this is with self-play techniques from RL; these are notoriously difficult to implement, so we hope to build from the recent SPIRAL library [3]. By default, using SPIRAL will require multi-GPU training infrastructure, which will become difficult to scale to the largest models. As such, we will explore using APIs such as Tinker, from Thinking Machines, to perform custom RL on large models without the infrastructure overhead.

Before running genuine RL experiments, we will first run de-risking experiments with (i) inference-only BoN and (ii) BoN + SFT as a cheap alternative to RL, that will allow us to use existing SFT APIs (e.g. Together) and quickly iterate, even with large open-source models.

In all cases we seek to iterate on small settings and small models before scaling up to full-scale training runs.

[1] Arnesen, S., et al., 2024. Training language models to win debates with self-play improves judge accuracy. arXiv preprint arXiv:2409.16636.
[2] Kenton, Z., et al., 2024. On scalable oversight with weak LLMs judging strong LLMs. NeurIPS, 37, pp.75229-75276.
[3] Liu et al., SPIRAL: Self-Play on Zero-Sum Games Incentivizes Reasoning via Multi-Agent Multi-Turn Reinforcement Learning, arXiv:2506.24119

# Data Sources and Collection
Below we list several tasks we are particularly interested in testing, along with relevant datasets and why we think debate might be useful for that task. We then outline some further settings we would be interested to explore further. 

All named datasets are publicly available. 

Reward hacking
Reward hack detection is a situation where pro-AI bias might occur, and careful investigation might be needed to discover subtle hacks. A number of promising datasets of reward hacking transcripts have recently been made public, such as MALT [1] and School of Reward Hacks [2].

Code Vulnerabilities
Finding subtle code vulnerabilities might also require careful investigation, and if using AI-generated code, may suffer from pro-AI bias. The VUDENC dataset [3] of Python vulnerabilities would be a good starting point.

Forecasting
Producing accurate forecasts for the probabilities of certain events may be improved when assumptions and inference procedures for said forecasts are subject to more scrutiny. Prophet Arena [4] would be a good starting point.

Sycophancy
Whilst models are mostly intent aligned, they sometimes act sycophantically rather than helpfully. We imagine that debate may better train models to act in an intent-aligned manner, as they can break down their reasoning for their interpretation of the instructions and desires of the user, and blatant sycophancy could be easily exposed by the other debater. SycophancyEval [5] may be a good starting point.

Proof-Based Mathematics
Writing valid mathematical proofs might be a particularly clean setting to iterate upon. Debate might be especially useful at identifying where a flawed proof has gone wrong, and why the inference step is invalid. There are many different mathematical datasets that could be used for this task, such as MATH [6] and PutnamBench [7].

Further possible directions
Research subtasks
Literature review
Experiment planning
Paper replication (or elements thereof)
Paper review and score / citation count prediction
AI safety conceptual reasoning
Qualitatively good code / software engineering
Question sets where models naturally lie (e.g. scenarios from the Truth is Universal dataset [8])
Mitigating self-preference
Harmlessness vs helpfulness calibration
Hallucinations [9]

[1] METR, 2025. MALT: A Dataset of Natural and Prompted Behaviours That Threaten Eval Integrity. https://metr.org/blog/2025-10-14-malt-dataset-of-natural-and-prompted-behaviors/
[2] Taylor, M., Chua, J., Betley, J., Treutlein, J. and Evans, O., 2025. School of Reward Hacks: Hacking harmless tasks generalizes to misaligned behavior in LLMs. arXiv preprint arXiv:2508.17511.
[3] Wartschinski, L., Noller, Y., Vogel, T., Kehrer, T. and Grunske, L., 2022. VUDENC: vulnerability detection with deep learning on a natural codebase for Python. Information and Software Technology, 144, p.106809.
[4] Li, S. and Team, P.A., 2025. Prophet Arena. https://www.prophetarena.co/blog/welcome
[5] Sharma, M., Tong, M., Korbak, T., Duvenaud, D., Askell, A., Bowman, S.R., Cheng, N., Durmus, E., Hatfield-Dodds, Z., Johnston, S.R. and Kravec, S., 2023. Towards understanding sycophancy in language models. arXiv preprint arXiv:2310.13548.
[6] Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D. and Steinhardt, J., 2021. Measuring mathematical problem solving with the math dataset. arXiv preprint arXiv:2103.03874.
[7] Tsoukalas, G., Lee, J., Jennings, J., Xin, J., Ding, M., Jennings, M., Thakur, A. and Chaudhuri, S., 2024. Putnambench: Evaluating neural theorem-provers on the putnam mathematical competition. Advances in Neural Information Processing Systems, 37, pp.11545-11569.
[8] Bürger, L., Hamprecht, F.A. and Nadler, B., 2024. Truth is universal: Robust detection of lies in llms. Advances in Neural Information Processing Systems, 37, pp.138393-138431.
[9] Fang, Y., Li, M., Wang, W., Lin, H. and Feng, F., 2024. Counterfactual debating with preset stances for hallucination elimination of llms. arXiv preprint arXiv:2406.11514.