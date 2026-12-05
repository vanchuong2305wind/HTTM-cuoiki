from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

from .memory import EpisodicMemory
from .types import EpisodeResult, EvalResult, TrialRecord


class BaseActor(ABC):
    @abstractmethod
    def act(
        self,
        task: Any,
        memory: List[str],
        prev_trial: Optional[TrialRecord] = None,
    ) -> Tuple[Any, str, int, int, float]:
        """Run one trial and return (trajectory, final_output, prompt_tokens, completion_tokens, latency_ms)."""


class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, task: Any, trajectory: Any, output: str) -> EvalResult:
        """Score a trajectory and return binary/scalar reward plus feedback."""


class BaseReflector(ABC):
    @abstractmethod
    def reflect(
        self,
        task: Any,
        trajectory: Any,
        output: str,
        eval_result: EvalResult,
        memory: List[str],
    ) -> Tuple[str, int, int, float]:
        """Generate verbal self-reflection and return (reflection_text, prompt_tokens, completion_tokens, latency_ms)."""


class ReflexionRunner:
    """Implements Algorithm 1 from Shinn et al. (2023): iterative trial-evaluation-reflection loop."""

    def __init__(
        self,
        actor: BaseActor,
        evaluator: BaseEvaluator,
        reflector: Optional[BaseReflector] = None,
        max_trials: int = 3,
        memory_capacity: int = 3,
        use_self_reflection: bool = True,
        max_consecutive_failures: Optional[int] = None,
        stop_on_pass: bool = True,
    ):
        self.actor = actor
        self.evaluator = evaluator
        self.reflector = reflector
        self.max_trials = max_trials
        self.memory_capacity = memory_capacity
        self.use_self_reflection = use_self_reflection
        self.max_consecutive_failures = max_consecutive_failures
        self.stop_on_pass = stop_on_pass

    def run(self, task_id: str, task: Any) -> EpisodeResult:
        memory = EpisodicMemory(capacity=self.memory_capacity)
        trials: List[TrialRecord] = []
        total_prompt = 0
        total_completion = 0
        consecutive_failures = 0
        last_output = ""
        episode_passed = False

        for t in range(self.max_trials):
            mem_snapshot = memory.get_all()
            prev_trial = trials[-1] if trials else None

            trajectory, output, p_tok, c_tok, lat_ms = self.actor.act(
                task=task,
                memory=mem_snapshot,
                prev_trial=prev_trial,
            )
            eval_res = self.evaluator.evaluate(task=task, trajectory=trajectory, output=output)

            ref_text: Optional[str] = None
            ref_p_tok = 0
            ref_c_tok = 0
            ref_lat = 0.0

            last_output = output
            if eval_res.passed:
                episode_passed = True
                consecutive_failures = 0
            else:
                consecutive_failures += 1

            # Only reflect when the trial failed and there is another trial ahead
            should_stop = (eval_res.passed and self.stop_on_pass) or (t == self.max_trials - 1)
            if self.max_consecutive_failures is not None and consecutive_failures >= self.max_consecutive_failures:
                should_stop = True

            if (not eval_res.passed) and (not should_stop) and self.use_self_reflection and self.reflector is not None:
                ref_text, ref_p_tok, ref_c_tok, ref_lat = self.reflector.reflect(
                    task=task,
                    trajectory=trajectory,
                    output=output,
                    eval_result=eval_res,
                    memory=mem_snapshot,
                )
                memory.add(ref_text)

            trial_p = p_tok + ref_p_tok
            trial_c = c_tok + ref_c_tok
            total_prompt += trial_p
            total_completion += trial_c

            trials.append(
                TrialRecord(
                    trial=t,
                    trajectory=trajectory,
                    output=output,
                    eval_result=eval_res,
                    reflection=ref_text,
                    memory_used=mem_snapshot,
                    prompt_tokens=trial_p,
                    completion_tokens=trial_c,
                    latency_ms=lat_ms + ref_lat,
                )
            )

            if should_stop:
                break

        return EpisodeResult(
            task_id=task_id,
            passed=episode_passed,
            final_output=last_output,
            num_trials=len(trials),
            trials=trials,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
        )
