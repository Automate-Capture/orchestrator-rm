"""Bradley-Terry reward model that scores multi-agent traces, trained on pairs ranked by cost."""

__version__ = "0.1.0"

from .orchestrator import Orchestrator
from .reward_model import OrchestratorRewardModel

__all__ = ["Orchestrator", "OrchestratorRewardModel"]
