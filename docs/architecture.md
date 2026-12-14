# Architecture

OrchestrateRM is a short pipeline. Mock agents produce traces, traces are paired by cost, a reward model is fitted on the pairs, and an optional policy network is trained against the reward model.

```mermaid
flowchart LR
    A["Synthetic traces"]
    B["Pair generation"]
    C["Reward model"]
    D["Evaluation"]
    E["Orchestrator policy"]
    A --> B
    B --> C
    C --> D
    C --> E
```

A *trace* is a dict with `query`, `events` (a list of `select`, `tool_call` and `result` events, each with an agent name, a token count and a step number), `outcome` (the text of the last result) and `metadata` (`total_tokens`, `total_calls`).

## Modules

All modules are in `src/orchestrator_rm/`.

| Module | Description |
|--------|-------------|
| `cost_metric` | `CostMetric`: `token_weight × total_tokens + call_penalty × total_calls` (1.0 and 100.0 by default). |
| `data_utils` | `SyntheticDataset`: arithmetic queries ("Compute: a op b") and four fixed agent strategies (`efficient`, `moderate`, `thorough`, `wasteful`) over five mock agents. |
| `trace_collector` | `TraceCollector`: runs registered agent functions on a query and logs every step as events. `step` adds one agent call to a partial trace. |
| `pair_generator` | `PairGenerator`: groups traces by `outcome` and pairs every two traces in a group whose costs differ; the cheaper one is the winner. |
| `encoder` | `TraceEncoder`: embeds each event from its type, agent and two scaled numbers, runs a transformer encoder and averages the outputs into one vector. |
| `reward_model` | `OrchestratorRewardModel`: the encoder plus a two-layer head that outputs one score. `fit` minimises `-log sigmoid(score_winner - score_loser)` with Adam, one pair at a time. Also `score`, `save` and `load`. |
| `eval` | `Evaluator`: `evaluate_pairwise` scores two traces; `run_acceptance_test` checks that the one-call trace outscores the five-call trace. |
| `orchestrator` | `Orchestrator`: a small network that picks the next agent from the step count, token count and last agent. `policy_gradient_step` uses the reward model's score as the reward, with no baseline. |
| `trainer` | `OrchestrationTrainer`: builds data and pairs, fits the reward model, then trains an `Orchestrator` against it. |

## Limits

- The agents are mocks that return canned text and random token counts. No real model or tool is called.
- The pair label is the cost formula, so the reward model is trained to reproduce that formula. It is never given whether an answer is correct.
- `OrchestratorRewardModel.load` calls `torch.load(..., weights_only=False)`: load only checkpoints you made yourself.
