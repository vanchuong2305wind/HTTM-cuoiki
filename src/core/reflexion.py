from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from .memory import EpisodicMemory
from .smart_memory import SmartEpisodicMemory, estimate_tokens
from .types import EpisodeResult, EvalResult, TrialRecord


def finish_steps(steps):
    """Consume a pipeline without displaying events and return its normal result."""
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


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


def _extract_query_text(task: Any) -> str:
    if isinstance(task, dict):
        return " ".join(str(task.get(k, "")) for k in ("prompt", "question", "description", "entry_point"))
    return str(task)


class ReflexionRunner:
    """
    Implements Algorithm 1 from Shinn et al. (2023) with optional extensions:
      - `memory_type="fifo"`: exact sliding-window memory from the original paper.
      - `memory_type="smart"`: structured, deduplicated, relevance-ranked, token-budgeted memory.
      - `score_threshold`: optional early-stop cutoff for the evaluator score.
      - `stop_on_stagnation`: stops early when consecutive failures repeat an output and its feedback.
    """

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
        memory_type: str = "fifo",
        memory_token_budget: int = 180,
        score_threshold: Optional[float] = None,
        stop_on_stagnation: bool = False,
        memory_bank_path: Optional[str] = None,
        use_cross_task_bank: bool = False,
    ):
        self.actor = actor
        self.evaluator = evaluator
        self.reflector = reflector
        self.max_trials = max_trials
        self.memory_capacity = memory_capacity
        self.use_self_reflection = use_self_reflection
        self.max_consecutive_failures = max_consecutive_failures
        self.stop_on_pass = stop_on_pass
        self.memory_type = memory_type
        self.memory_token_budget = memory_token_budget
        self.score_threshold = score_threshold
        self.stop_on_stagnation = stop_on_stagnation
        self.memory_bank_path = memory_bank_path
        self.use_cross_task_bank = use_cross_task_bank

    def run(self, task_id: str, task: Any) -> EpisodeResult:
        return finish_steps(self.run_steps(task_id, task))

    def run_steps(self, task_id: str, task: Any, act_steps=None, *, report_progress=False):
        evidence = self.memory_type == "evidence"
        use_smart = self.memory_type in ("smart", "evidence")
        fifo_mem = EpisodicMemory(capacity=self.memory_capacity)
        smart_mem = SmartEpisodicMemory(
            capacity=self.memory_capacity,
            max_tokens=self.memory_token_budget,
            bank_path=self.memory_bank_path,
        )

        trials: List[TrialRecord] = []
        total_prompt = 0
        total_completion = 0
        consecutive_failures = 0
        last_output = ""
        episode_passed = False
        stop_reason = "max_trials"
        last_mem_stats: Dict[str, int] = {}
        query_base = _extract_query_text(task)

        for t in range(self.max_trials):
            prev_trial = trials[-1] if trials else None
            if use_smart:
                query = query_base
                if prev_trial is not None and prev_trial.eval_result.feedback:
                    query = f"{query_base} {prev_trial.eval_result.feedback}"
                mem_snapshot, last_mem_stats = smart_mem.retrieve(
                    query=query,
                    current_trial=t,
                    include_bank=self.use_cross_task_bank,
                )
            else:
                mem_snapshot = fifo_mem.get_all()
                last_mem_stats = {
                    "entries_total": len(mem_snapshot),
                    "entries_selected": len(mem_snapshot),
                    "memory_tokens_used": sum(estimate_tokens(m) for m in mem_snapshot),
                    "raw_memory_tokens": sum(estimate_tokens(m) for m in mem_snapshot),
                    "dedup_skipped": 0,
                }

            if prev_trial is not None:
                yield {"kind": "memory", "trial": t + 1, "notes": mem_snapshot,
                       "memory_type": self.memory_type, "previous_answer": prev_trial.output}
            if report_progress:
                yield {"kind": "progress", "phase": "solution", "trial": t + 1}
            if act_steps is None:
                prediction = self.actor.act(task=task, memory=mem_snapshot, prev_trial=prev_trial)
            else:
                prediction = yield from act_steps(task, mem_snapshot, prev_trial)
            trajectory, output, p_tok, c_tok, lat_ms = prediction
            yield {"kind": "answer", "trial": t + 1, "answer": output}
            if report_progress:
                yield {"kind": "progress", "phase": "test_grade", "trial": t + 1}
            eval_res = self.evaluator.evaluate(task=task, trajectory=trajectory, output=output)
            if evidence and prev_trial is not None:
                eval_res.details["memory_evidence"] = smart_mem.observe_repair(
                    prev_trial.eval_result.details.get("per_test", []), eval_res.details.get("per_test", [])
                )
            yield {"kind": "grade", "trial": t + 1, "answer": output,
                   "passed": eval_res.passed, "details": eval_res.details, "feedback": eval_res.feedback}

            trial_passed = eval_res.passed
            reached_threshold = (
                not trial_passed
                and self.score_threshold is not None
                and eval_res.score >= self.score_threshold
            )

            ref_text: Optional[str] = None
            ref_p_tok = 0
            ref_c_tok = 0
            ref_lat = 0.0

            last_output = output
            if trial_passed:
                episode_passed = True
                consecutive_failures = 0
            else:
                consecutive_failures += 1

            is_stagnated = (
                self.stop_on_stagnation
                and (not trial_passed)
                and prev_trial is not None
                and (not prev_trial.eval_result.passed)
                and eval_res.score <= prev_trial.eval_result.score
                and bool(output.strip())
                and bool(eval_res.feedback.strip())
                and output.strip() == prev_trial.output.strip()
                and eval_res.feedback.strip() == prev_trial.eval_result.feedback.strip()
            )

            should_stop = False
            if trial_passed and self.stop_on_pass:
                should_stop = True
                stop_reason = "passed"
            elif reached_threshold and self.stop_on_pass:
                should_stop = True
                stop_reason = "score_threshold"
            elif is_stagnated:
                should_stop = True
                stop_reason = "stagnation"
            elif self.max_consecutive_failures is not None and consecutive_failures >= self.max_consecutive_failures:
                should_stop = True
                stop_reason = "consecutive_failures"
            elif t == self.max_trials - 1:
                should_stop = True
                stop_reason = "max_trials"

            if (not trial_passed) and (not should_stop) and self.use_self_reflection and self.reflector is not None:
                if report_progress:
                    yield {"kind": "progress", "phase": "reflection", "trial": t + 1}
                ref_text, ref_p_tok, ref_c_tok, ref_lat = self.reflector.reflect(
                    task=task,
                    trajectory=trajectory,
                    output=output,
                    eval_result=eval_res,
                    memory=mem_snapshot,
                )
                if use_smart:
                    severity = 1.0 - max(0.0, min(1.0, eval_res.score))
                    smart_mem.add(
                        ref_text,
                        trial=t,
                        severity=max(0.2, severity),
                        task_id=task_id,
                        persist_to_bank=self.use_cross_task_bank,
                        target_test=eval_res.details.get("reflection_target", ""),
                    )
                else:
                    fifo_mem.add(ref_text)
                yield {"kind": "reflection", "trial": t + 1, "text": ref_text}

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
            metadata={
                "memory_type": self.memory_type,
                "stop_reason": stop_reason,
                "memory_stats": last_mem_stats,
                "estimated_memory_tokens_total": sum(
                    estimate_tokens(entry) for trial in trials for entry in trial.memory_used
                ),
            },
        )
