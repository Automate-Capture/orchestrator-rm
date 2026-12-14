# Research Background

## Reward Modeling for Multi-Agent Orchestration

### What problem does this address?

A multi-agent system has an *orchestrator* that decides which sub-agent (a calculator, a planner, a searcher) to call next. Two runs can reach the same answer by very different routes, and a shorter route is usually better. Judging routes by hand does not scale, and a final-answer check says nothing about the route taken.

The question this repository explores is narrow: if a cost can be computed from a trace alone (here, tokens plus 100 per agent call), can a small network be trained to score traces from their shape, so that the score can later stand in for the cost formula?

### Method

1. Run queries through several agent strategies and log each run as a trace (`SyntheticDataset`, `TraceCollector`).
2. Group traces that ended with the same outcome and, within each group, treat the cheaper trace as the winner of each pair (`PairGenerator`, `CostMetric`).
3. Fit a reward model so that the winner scores higher, by minimising the Bradley-Terry loss `-log sigmoid(score_winner - score_loser)` (`OrchestratorRewardModel.fit`). The model reads a trace as a sequence of events through a small transformer encoder (`TraceEncoder`).
4. Optionally, train an `Orchestrator` policy with a REINFORCE-style update that uses the reward model's score as the reward (`OrchestrationTrainer`).

The Bradley-Terry model (Bradley and Terry, 1952) gives the probability that item *i* beats item *j* as `exp(r_i) / (exp(r_i) + exp(r_j))`; training on pairs by gradient descent is the approach of Burges et al. (2005) for ranking. Learning a reward from pairwise comparisons is the approach of Christiano et al. (2017), who used human judgements; here the comparisons come from a cost formula instead.

### What is and is not shown

- Everything runs on synthetic data: five mock agents that return canned text and random token counts, on arithmetic questions.
- The label is the cost formula, so the model is trained to reproduce that formula. It is not given whether an answer is correct.
- The repository records no results: no accuracy, no comparison with another method, no test on a real multi-agent system. The test suite checks that the code runs, that the training loss falls on small synthetic sets, and that a small run ranks a hand-made efficient trace above an inefficient one.
- The repository contains no benchmark scripts, no integration with other orchestration frameworks and no CI workflow.

### References

1. Bradley, R. A., and Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika* 39(3/4), 324-345. doi:10.1093/biomet/39.3-4.324
2. Christiano, P. F., Leike, J., Brown, T. B., Martic, M., Legg, S., and Amodei, D. (2017). Deep reinforcement learning from human preferences. arXiv:1706.03741.
3. Burges, C., Shaked, T., Renshaw, E., Lazier, A., Deeds, M., Hamilton, N., and Hullender, G. (2005). Learning to rank using gradient descent. *Proceedings of the 22nd International Conference on Machine Learning*, 89-96. doi:10.1145/1102351.1102363
4. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning* 8, 229-256. doi:10.1023/A:1022672621406
5. Kingma, D. P., and Ba, J. (2014). Adam: A method for stochastic optimization. arXiv:1412.6980.
