from typing import Any, Dict, List, Optional, Tuple

from src.core.reflexion import BaseActor, BaseEvaluator, BaseReflector, ReflexionRunner, finish_steps
from src.core.types import EvalResult, TrialRecord
from src.llm.client import BaseLLMClient
from src.reasoning.metrics import exact_match, token_f1
from src.reasoning.review import AnswerReviewer
from src.reasoning.prompts import (
    build_cot_messages,
    build_react_step_messages,
    build_reasoning_reflection_messages,
)
from src.reasoning.wiki_env import ReActWikiEnv, parse_react_action


class HotPotQAEvaluator(BaseEvaluator):
    """Exact-Match binary evaluator matching Section 4.2 of Shinn et al. (2023)."""

    def evaluate(self, task: Dict[str, Any], trajectory: Any, output: str) -> EvalResult:
        gold = task["answer"]
        em = exact_match(output, gold)
        f1 = token_f1(output, gold)
        return EvalResult(
            passed=em,
            score=1.0 if em else 0.0,
            feedback="Answer is CORRECT" if em else "Answer is INCORRECT",
            details={"exact_match": em, "f1": f1, "gold_answer": gold},
        )


class CoTActor(BaseActor):
    def __init__(
        self,
        llm: BaseLLMClient,
        use_gt_context: bool = True,
        use_episodic_trajectory: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 384,
        direct_answer: bool = False,
    ):
        self.llm = llm
        self.use_gt_context = use_gt_context
        self.use_episodic_trajectory = use_episodic_trajectory
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.direct_answer = direct_answer

    def act(
        self,
        task: Dict[str, Any],
        memory: List[str],
        prev_trial: Optional[TrialRecord] = None,
    ) -> Tuple[Any, str, int, int, float]:
        context = task.get("gt_context") if self.use_gt_context else None
        prev_traj = None
        if self.use_episodic_trajectory and prev_trial is not None:
            prev_traj = str(prev_trial.trajectory)

        messages = build_cot_messages(
            question=task["question"],
            context=context,
            reflections=memory,
            prev_trajectory=prev_traj,
            direct_answer=self.direct_answer,
        )
        resp = self.llm.chat(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        content = resp.content.strip()
        action_type, arg = parse_react_action(content)
        if self.direct_answer:
            answer = "" if resp.finish_reason == "length" else content
            if answer.startswith(("Finish[", "Action: Finish[")) and action_type == "Finish":
                answer = arg
        else:
            lines = content.splitlines()
            answer = arg if action_type == "Finish" else (lines[-1].strip() if lines else "")
        return content, answer, resp.prompt_tokens, resp.completion_tokens, resp.latency_ms


class ReActActor(BaseActor):
    def __init__(
        self,
        llm: BaseLLMClient,
        max_steps: int = 6,
        env_mode: str = "local",
        use_episodic_trajectory: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ):
        self.llm = llm
        self.max_steps = max_steps
        self.env_mode = env_mode
        self.use_episodic_trajectory = use_episodic_trajectory
        self.temperature = temperature
        self.max_tokens = max_tokens

    def act(
        self,
        task: Dict[str, Any],
        memory: List[str],
        prev_trial: Optional[TrialRecord] = None,
    ) -> Tuple[Any, str, int, int, float]:
        return finish_steps(self.act_steps(task, memory, prev_trial))

    def act_steps(self, task, memory, prev_trial=None):
        env = ReActWikiEnv(paragraphs=task.get("paragraphs", []), mode=self.env_mode)
        prev_traj = str(prev_trial.trajectory) if (self.use_episodic_trajectory and prev_trial) else None

        lines: List[str] = []
        total_p = total_c = 0
        total_lat = 0.0
        final_answer = ""

        for step in range(1, self.max_steps + 1):
            scratchpad = "\n".join(lines)
            messages = build_react_step_messages(
                question=task["question"],
                scratchpad=scratchpad,
                step_num=step,
                reflections=memory,
                prev_trajectory=prev_traj,
            )
            resp = self.llm.chat(
                messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stop=[f"\nObservation {step}:", f"Observation {step}:"],
            )
            total_p += resp.prompt_tokens
            total_c += resp.completion_tokens
            total_lat += resp.latency_ms

            text = resp.content.strip()
            lines.append(text)

            action_type, arg = parse_react_action(text)
            obs, done, ans = env.step(action_type, arg)
            if not done:
                yield {"kind": "lookup", "trial": prev_trial.trial + 2 if prev_trial else 1,
                       "action": action_type, "query": arg, "observation": obs}
            lines.append(f"Observation {step}: {obs}")
            if done and ans is not None:
                final_answer = ans
                break

        trajectory_text = "\n".join(lines)
        return trajectory_text, final_answer, total_p, total_c, total_lat


class ReasoningReflector(BaseReflector):
    def __init__(
        self,
        llm: BaseLLMClient,
        use_gt_context: bool = False,
        structured: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ):
        self.llm = llm
        self.use_gt_context = use_gt_context
        self.structured = structured
        self.temperature = temperature
        self.max_tokens = max_tokens

    def reflect(
        self,
        task: Dict[str, Any],
        trajectory: Any,
        output: str,
        eval_result: EvalResult,
        memory: List[str],
    ) -> Tuple[str, int, int, float]:
        context = task.get("gt_context") if self.use_gt_context else None
        messages = build_reasoning_reflection_messages(
            question=task["question"],
            trajectory_text=str(trajectory),
            memory=memory,
            context=context,
            structured=self.structured,
            review_feedback=eval_result.feedback if "review" in eval_result.details else None,
        )
        resp = self.llm.chat(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        return resp.content.strip(), resp.prompt_tokens, resp.completion_tokens, resp.latency_ms


class ReasoningExperimentRunner:
    """
    Supports all HotPotQA strategies from Section 4.2 & Figure 4:
      - cot_only, cot_reflexion
      - cot_gt_only, cot_gt_epm, cot_gt_reflexion, cot_gt_epm_reflexion
      - react_only, react_reflexion
    Supports both paper FIFO memory (`memory_type="fifo"`) and structured token-budgeted memory (`memory_type="smart"`).
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        strategy: str = "cot_gt_reflexion",
        max_trials: int = 5,
        max_consecutive_failures: Optional[int] = 3,
        memory_capacity: int = 3,
        max_react_steps: int = 6,
        env_mode: str = "local",
        temperature: float = 0.0,
        memory_type: str = "fifo",
        memory_token_budget: int = 180,
        stop_on_stagnation: bool = False,
        memory_bank_path: Optional[str] = None,
        use_cross_task_bank: bool = False,
        self_review: bool = False,
    ):
        self.llm = llm
        self.strategy = strategy
        self.max_trials = max_trials
        self.max_consecutive_failures = max_consecutive_failures
        self.memory_capacity = memory_capacity
        self.max_react_steps = max_react_steps
        self.env_mode = env_mode
        self.temperature = temperature
        self.memory_type = memory_type
        self.memory_token_budget = memory_token_budget
        self.stop_on_stagnation = stop_on_stagnation
        self.memory_bank_path = memory_bank_path
        self.use_cross_task_bank = use_cross_task_bank
        self.self_review = self_review

    def solve(self, item: Dict[str, Any]) -> Dict[str, Any]:
        return finish_steps(self.solve_steps(item))

    def solve_steps(self, item):
        s = self.strategy
        use_reflection = "reflexion" in s
        use_epm = "epm" in s
        use_gt = "cot_gt" in s
        is_react = s.startswith("react")

        if is_react:
            actor: BaseActor = ReActActor(
                llm=self.llm,
                max_steps=self.max_react_steps,
                env_mode=self.env_mode,
                use_episodic_trajectory=use_epm,
                temperature=self.temperature,
            )
        else:
            actor = CoTActor(
                llm=self.llm,
                use_gt_context=use_gt,
                use_episodic_trajectory=use_epm,
                temperature=self.temperature,
                max_tokens=1200 if self.self_review else 384,
                direct_answer=self.self_review,
            )

        reviewer = AnswerReviewer(self.llm, item.get("gt_context", "") if use_gt else "") if self.self_review else None
        evaluator = reviewer if reviewer else HotPotQAEvaluator()
        reflector = ReasoningReflector(
            llm=self.llm,
            use_gt_context=use_gt,
            structured=(self.memory_type == "smart"),
            temperature=self.temperature,
            max_tokens=512 if self.self_review else 256,
        )

        runner = ReflexionRunner(
            actor=actor,
            evaluator=evaluator,
            reflector=reflector,
            max_trials=self.max_trials,
            memory_capacity=self.memory_capacity,
            use_self_reflection=use_reflection,
            max_consecutive_failures=self.max_consecutive_failures,
            stop_on_pass=True,
            memory_type=self.memory_type,
            memory_token_budget=self.memory_token_budget,
            stop_on_stagnation=self.stop_on_stagnation,
            memory_bank_path=self.memory_bank_path,
            use_cross_task_bank=self.use_cross_task_bank,
        )
        ep = yield from runner.run_steps(item["task_id"], item, actor.act_steps if is_react else None)

        best_f1 = max((tr.eval_result.details.get("f1", 0.0) for tr in ep.trials), default=0.0)
        return {
            "task_id": item["task_id"],
            "question": item["question"],
            "gold_answer": item["answer"],
            "strategy": s,
            "memory_type": self.memory_type,
            "stop_reason": ep.metadata.get("stop_reason", "max_trials"),
            "memory_stats": ep.metadata.get("memory_stats", {}),
            "passed": ep.passed,
            "final_answer": ep.final_output,
            "best_f1": best_f1,
            "num_trials": ep.num_trials,
            "total_prompt_tokens": ep.total_prompt_tokens + (reviewer.prompt_tokens if reviewer else 0),
            "total_completion_tokens": ep.total_completion_tokens + (reviewer.completion_tokens if reviewer else 0),
            "trials": [tr.to_dict() for tr in ep.trials],
        }
