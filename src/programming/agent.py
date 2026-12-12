from typing import Any, Dict, List, Optional, Tuple

from src.core.reflexion import BaseActor, BaseEvaluator, BaseReflector, ReflexionRunner, finish_steps
from src.core.types import EvalResult, TrialRecord
from src.llm.client import BaseLLMClient
from src.programming.humanevalplus import grade_plus, load_plus_tests
from src.programming.prompts import (
    build_code_init_messages,
    build_code_refine_messages,
    build_code_reflection_messages,
    build_test_gen_messages,
)
from src.programming.sandbox import (
    extract_python_code,
    filter_valid_tests,
    run_ground_truth,
    run_internal_tests,
)


class CodeActor(BaseActor):
    def __init__(
        self,
        llm: BaseLLMClient,
        use_test_generation: bool = True,
        use_self_reflection: bool = True,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ):
        self.llm = llm
        self.use_test_generation = use_test_generation
        self.use_self_reflection = use_self_reflection
        self.temperature = temperature
        self.max_tokens = max_tokens

    def act(
        self,
        task: Dict[str, Any],
        memory: List[str],
        prev_trial: Optional[TrialRecord] = None,
    ) -> Tuple[Any, str, int, int, float]:
        prompt = task["prompt"]
        entry_point = task["entry_point"]

        if prev_trial is None:
            messages = build_code_init_messages(prompt)
        else:
            messages = build_code_refine_messages(
                prompt=prompt,
                prev_code=prev_trial.output,
                test_feedback=prev_trial.eval_result.feedback,
                reflections=memory,
                use_test_generation=self.use_test_generation,
                use_self_reflection=self.use_self_reflection,
            )

        resp = self.llm.chat(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        code = extract_python_code(
            resp.content,
            prompt=prompt,
            entry_point=entry_point,
            previous_code=prev_trial.output if prev_trial is not None else None,
        )
        return {"raw_response": resp.content, "code": code}, code, resp.prompt_tokens, resp.completion_tokens, resp.latency_ms


class CodeUnitTestEvaluator(BaseEvaluator):
    def __init__(self, use_test_generation: bool = True, timeout: float = 3.0):
        self.use_test_generation = use_test_generation
        self.timeout = timeout

    def evaluate(self, task: Dict[str, Any], trajectory: Any, output: str) -> EvalResult:
        if not self.use_test_generation:
            # Table 3 "Test generation omission": without unit tests, agent cannot verify early exit
            return EvalResult(passed=False, score=0.0, feedback="", details={"tests_used": 0})

        tests = task.get("generated_tests", [])
        all_passed, feedback, per_test = run_internal_tests(output, tests, timeout=self.timeout)
        n_pass = sum(1 for item in per_test if item["passed"])
        score = n_pass / len(per_test) if per_test else 0.0
        return EvalResult(
            passed=all_passed,
            score=score,
            feedback=feedback,
            details={"tests_used": len(tests), "tests_passed": n_pass, "per_test": per_test},
        )


class CodeReflector(BaseReflector):
    def __init__(
        self,
        llm: BaseLLMClient,
        use_test_generation: bool = True,
        structured: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 384,
    ):
        self.llm = llm
        self.use_test_generation = use_test_generation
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
        messages = build_code_reflection_messages(
            prompt=task["prompt"],
            prev_code=output,
            test_feedback=eval_result.feedback,
            memory=memory,
            use_test_generation=self.use_test_generation,
            structured=self.structured,
        )
        if self.structured:
            failed = next((r["test"] for r in eval_result.details.get("per_test", []) if not r["passed"]), "")
            if failed:
                eval_result.details["reflection_target"] = failed
                messages[-1]["content"] += f"\nFocus the Rule on this failing internal test: {failed}"
        resp = self.llm.chat(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        return resp.content.strip(), resp.prompt_tokens, resp.completion_tokens, resp.latency_ms


class ProgrammingExperimentRunner:
    """
    Runs one programming problem under any of the 4 Table 3 configurations:
      - base:           max_trials=1, use_test_generation=False, use_self_reflection=False
      - no_test:        max_trials=T, use_test_generation=False, use_self_reflection=True
      - no_reflection:  max_trials=T, use_test_generation=True,  use_self_reflection=False
      - reflexion:      max_trials=T, use_test_generation=True,  use_self_reflection=True
    Supports both paper FIFO memory (`memory_type="fifo"`) and structured token-budgeted memory (`memory_type="smart"`).
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        max_trials: int = 3,
        memory_capacity: int = 1,
        use_test_generation: bool = True,
        use_self_reflection: bool = True,
        max_generated_tests: int = 6,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        test_timeout: float = 3.0,
        memory_type: str = "fifo",
        memory_token_budget: int = 180,
        score_threshold: Optional[float] = None,
        stop_on_stagnation: bool = False,
        memory_bank_path: Optional[str] = None,
        use_cross_task_bank: bool = False,
    ):
        if score_threshold is not None and not 0.0 < score_threshold <= 1.0:
            raise ValueError("The internal test threshold must be greater than 0 and at most 1.")
        self.llm = llm
        self.max_trials = max_trials
        self.memory_capacity = memory_capacity
        self.use_test_generation = use_test_generation
        self.use_self_reflection = use_self_reflection
        self.max_generated_tests = max_generated_tests
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.test_timeout = test_timeout
        self.memory_type = memory_type
        self.memory_token_budget = memory_token_budget
        self.score_threshold = score_threshold
        self.stop_on_stagnation = stop_on_stagnation
        self.memory_bank_path = memory_bank_path
        self.use_cross_task_bank = use_cross_task_bank

    def generate_tests(self, problem: Dict[str, Any]) -> Tuple[List[str], int, int, float]:
        messages = build_test_gen_messages(
            prompt=problem["prompt"],
            entry_point=problem["entry_point"],
            max_tests=self.max_generated_tests,
        )
        resp = self.llm.chat(messages, temperature=self.temperature, max_tokens=512)
        tests = filter_valid_tests(
            resp.content,
            entry_point=problem["entry_point"],
            max_tests=self.max_generated_tests,
        )
        return tests, resp.prompt_tokens, resp.completion_tokens, resp.latency_ms

    def solve(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        return finish_steps(self.solve_steps(problem))

    def solve_steps(self, problem: Dict[str, Any], *, report_progress=False):
        task = {key: problem[key] for key in ("prompt", "entry_point")}
        test_p_tok = test_c_tok = 0
        test_lat = 0.0
        gen_tests: List[str] = []

        if self.use_test_generation:
            if report_progress:
                yield {"kind": "progress", "phase": "test_pack"}
            gen_tests, test_p_tok, test_c_tok, test_lat = self.generate_tests(problem)
        task["generated_tests"] = gen_tests
        if self.use_test_generation:
            yield {"kind": "test_pack", "tests": gen_tests}

        actor = CodeActor(
            llm=self.llm,
            use_test_generation=self.use_test_generation,
            use_self_reflection=self.use_self_reflection,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        evaluator = CodeUnitTestEvaluator(
            use_test_generation=self.use_test_generation,
            timeout=self.test_timeout,
        )
        reflector = CodeReflector(
            llm=self.llm,
            use_test_generation=self.use_test_generation,
            structured=(self.memory_type in ("smart", "evidence")),
            temperature=self.temperature,
        )

        runner = ReflexionRunner(
            actor=actor,
            evaluator=evaluator,
            reflector=reflector,
            max_trials=self.max_trials,
            memory_capacity=self.memory_capacity,
            use_self_reflection=self.use_self_reflection,
            stop_on_pass=self.use_test_generation,
            memory_type=self.memory_type,
            memory_token_budget=self.memory_token_budget,
            score_threshold=self.score_threshold,
            stop_on_stagnation=self.stop_on_stagnation,
            memory_bank_path=self.memory_bank_path,
            use_cross_task_bank=self.use_cross_task_bank,
        )
        ep = yield from runner.run_steps(task_id=problem["task_id"], task=task, report_progress=report_progress)

        last_trial = ep.trials[-1] if ep.trials else None
        evaluated_trials = (trial for trial in ep.trials if trial.eval_result.details.get("per_test"))
        # On ties, max keeps the earlier candidate because the repair has shown no improvement.
        selected_trial = max(evaluated_trials, key=lambda trial: trial.eval_result.score, default=last_trial)
        final_code = selected_trial.output if selected_trial is not None else ep.final_output
        final_eval = selected_trial.eval_result if selected_trial is not None else None
        internal_passed = final_eval.passed if final_eval and final_eval.details.get("per_test") else None
        yield {"kind": "submission", "trial": selected_trial.trial + 1 if selected_trial is not None else None,
               "scored": bool(final_eval and final_eval.details.get("per_test"))}
        if report_progress:
            yield {"kind": "progress", "phase": "standard"}
        # Select the submission before running the official benchmarks.
        gt_passed, gt_error = run_ground_truth(final_code, problem, timeout=5.0)

        result = {
            "task_id": problem["task_id"],
            "entry_point": problem["entry_point"],
            "benchmark": problem.get("benchmark", "humaneval"),
            "memory_type": self.memory_type,
            "stop_reason": ep.metadata.get("stop_reason", "max_trials"),
            "memory_stats": ep.metadata.get("memory_stats", {}),
            "estimated_memory_tokens_total": ep.metadata["estimated_memory_tokens_total"],
            "generated_tests": gen_tests,
            "num_generated_tests": len(gen_tests),
            "internal_passed": internal_passed,
            "gt_passed": gt_passed,
            "gt_error": gt_error,
            "num_trials": ep.num_trials,
            "selected_trial": selected_trial.trial if selected_trial is not None else None,
            "final_code": final_code,
            "total_prompt_tokens": ep.total_prompt_tokens + test_p_tok,
            "total_completion_tokens": ep.total_completion_tokens + test_c_tok,
            "test_gen_latency_ms": test_lat,
            "trials": [tr.to_dict() for tr in ep.trials],
        }
        if problem.get("benchmark") == "humaneval" and problem["task_id"] in load_plus_tests():
            if report_progress:
                yield {"kind": "progress", "phase": "plus"}
            result["plus_passed"], result["plus_error"] = grade_plus(
                final_code, problem["task_id"], problem["entry_point"]
            )
        return result
