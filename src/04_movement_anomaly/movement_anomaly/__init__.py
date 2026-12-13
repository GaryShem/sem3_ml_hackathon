"""Movement Anomaly Detection & Base Station Root-Cause Analysis.

MTS Hackathon: ML Engineer — Predictive Network Degradation & Root Cause.
Subtask 04: Detection of anomalies in user movements from cellular base station logs.
"""

from .config import AnomalyConfig
from .pipeline import run_pipeline

__all__ = ["AnomalyConfig", "run_pipeline"]
__version__ = "1.0.0"
