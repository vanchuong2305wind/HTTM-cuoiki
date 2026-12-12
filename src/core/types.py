from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    model: str = ""
    sources: List[Dict[str, str]] = field(default_factory=list)
    finish_reason: Optional[str] = None


@dataclass
class EvalResult:
    passed: bool
    score: float
    feedback: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialRecord:
    trial: int
    trajectory: Any
    output: str
    eval_result: EvalResult
    reflection: Optional[str] = None
    memory_used: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    task_id: str
    passed: bool
    final_output: str
    num_trials: int
    trials: List[TrialRecord] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReflexionConfig:
    task: str = "humaneval"
    strategy: str = "reflexion"
    max_trials: int = 3
    max_consecutive_failures: Optional[int] = None
    memory_capacity: int = 1
    use_test_generation: bool = True
    use_self_reflection: bool = True
    use_episodic_trajectory: bool = False
    max_generated_tests: int = 6
    evaluator_mode: str = "unit_test"
    temperature: float = 0.0
    max_tokens: int = 1024
