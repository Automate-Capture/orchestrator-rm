# Quick Start

The following example builds synthetic traces, fits the reward model and scores one hand-made pair. The training loop scores one trace at a time on the CPU, so it can take minutes.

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

The `winner` key says which trace the model scored higher. Nothing in the repository records how often the model picks the cheaper trace, and a run this small does not guarantee it picks the efficient one.

For the full public API, see the [API Reference](../reference.md). For how the
pieces fit together, see [Architecture](../architecture.md).
