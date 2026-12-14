# API Reference

The distribution is named `orchestrator-rm`; the package you import is `orchestrator_rm`. The top-level package exports `Orchestrator` and `OrchestratorRewardModel`; every other class is imported from its module.

```python
from orchestrator_rm import Orchestrator, OrchestratorRewardModel
from orchestrator_rm.cost_metric import CostMetric
from orchestrator_rm.data_utils import SyntheticDataset
from orchestrator_rm.encoder import TraceEncoder
from orchestrator_rm.eval import Evaluator
from orchestrator_rm.pair_generator import PairGenerator
from orchestrator_rm.trace_collector import TraceCollector
from orchestrator_rm.trainer import OrchestrationTrainer
```

## `CostMetric(token_weight=1.0, call_penalty=100.0)`

- `cost(trace) -> float`: `token_weight × metadata["total_tokens"] + call_penalty × metadata["total_calls"]`.

## `SyntheticDataset(seed=42)`

- `make_dataset(num_queries=50, traces_per_query=4) -> list[dict]`: arithmetic queries, each run through up to four fixed agent strategies.
- `make_contrastive_pair() -> (efficient, inefficient)`: one trace calling only `calculator` and one calling all five agents, for the query "Compute: 42 + 58".
- Properties `queries`, `collector` (available after one of the methods above) and `agent_names`.

## `TraceCollector()`

- `register_agent(name, handler)`: `handler(query, ctx)` returns a dict with `tokens`, `output_tokens`, `content` and `tool`.
- `collect(query, strategy, seed=None) -> dict`: runs the agents named in `strategy`, in order, and returns a trace.
- `step(partial_trace, agent_name, rng=None) -> dict`: returns a copy of the trace with one more agent call.
- Property `agent_names`.

## `PairGenerator(cost_metric=None)`

- `generate_pairs(traces) -> list[(winner, loser)]`: groups by `outcome`, pairs traces with different costs, the cheaper first.

## `TraceEncoder(d_model=64, nhead=4, num_layers=2)`

- `encode(trace) -> Tensor` of shape `(d_model,)`, `encode_batch(traces)`, `tokenize_trace(trace)`.

## `OrchestratorRewardModel(d_model=64, nhead=4, num_layers=2)`

A `torch.nn.Module`.

- `fit(pairs, epochs=10, lr=1e-3) -> list[float]`: Bradley-Terry training; returns the average loss per epoch.
- `score(trace) -> float`: the model's score for one trace.
- `save(path)`, `load(path)`: checkpoint with the agent vocabulary. `load` uses `weights_only=False`.

## `Evaluator(reward_model)`

- `evaluate_pairwise(trace_a, trace_b) -> dict` with keys `score_a`, `score_b`, `winner` (`"a"` or `"b"`) and `margin`.
- `run_acceptance_test() -> bool`: whether the model scores the efficient hand-made trace above the inefficient one.

## `Orchestrator(agent_names, d_model=64, hidden_dim=128)`

A `torch.nn.Module` policy network (`d_model` is accepted but not used).

- `select_agent(partial_trace, temperature=1.0) -> (agent_name, log_prob)`.
- `run(query, collector, max_steps=3, temperature=1.0, seed=None) -> (trace, log_probs)`.
- `policy_gradient_step(traces_and_logprobs, reward_model, optimizer) -> float`: one REINFORCE-style update with the reward model's score as the reward.

## `OrchestrationTrainer(d_model=64, nhead=4, num_layers=2, hidden_dim=128, seed=42)`

- `train(num_queries=50, rm_epochs=10, policy_epochs=5, rm_lr=1e-3, policy_lr=1e-4) -> dict` with `rm_losses`, `policy_losses`, `num_pairs` and `num_traces`. The trained models are left in `reward_model` and `orchestrator`.
