# OrchestrateRM

OrchestrateRM trains a small neural network to score how efficiently a team of AI agents handled a task, using the agents' own logs as the only training signal.

**Status:** an experimental implementation, installed from source and not published to PyPI. Everything in the repository runs on synthetic data: arithmetic questions answered by five mock agents that return canned text and random token counts. It has not been tried on a real multi-agent system, and it records no results.

A *trace* is the log of one run: which agents were called, in what order, and how many tokens each used. The package groups traces that ended with the same answer, ranks them by cost (tokens plus 100 per agent call), and treats the cheaper trace as the winner of each pair. A reward model, a small transformer over the trace's events, is trained on those pairs with the Bradley-Terry loss so that the winner scores higher. No human labels are involved.

Because the label is cost, the model learns to reproduce the cost formula's preferences from the shape of a trace. It does not learn whether an answer is correct, and this repository does not measure whether it learns anything beyond that formula. An `Orchestrator` policy network, trained against the reward model with a REINFORCE-style update, is also included.

## Quick start

```python
from orchestrator_rm.cost_metric import CostMetric
from orchestrator_rm.data_utils import SyntheticDataset
from orchestrator_rm.pair_generator import PairGenerator
from orchestrator_rm.reward_model import OrchestratorRewardModel
from orchestrator_rm.eval import Evaluator

# 1. Build a synthetic dataset of orchestration traces
dataset = SyntheticDataset(seed=42)
traces = dataset.make_dataset(num_queries=16, traces_per_query=4)

# 2. Pairs: within each answer group, the cheaper trace wins
pairs = PairGenerator(CostMetric()).generate_pairs(traces)

# 3. Fit the Bradley–Terry reward model
model = OrchestratorRewardModel(d_model=16, nhead=4, num_layers=1)
model.fit(pairs, epochs=12, lr=1e-3)

# 4. Score a hand-made pair: one agent call versus five
efficient, inefficient = dataset.make_contrastive_pair()
result = Evaluator(model).evaluate_pairwise(efficient, inefficient)
print(result)   # a dict: score_a, score_b, winner ('a' or 'b'), margin
```

See [Installation](getting-started/installation.md) and the [Quick Start guide](getting-started/quick-start.md) to go further, or the [API Reference](reference.md).
