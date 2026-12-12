from typing import Dict, List, Optional


COT_FEW_SHOT = """Example 1:
Question: What profession does John Lanchester and Alan Dean Foster have in common?
Thought: John Lanchester is a novelist, journalist, and critic. Alan Dean Foster is a novelist and screenwriter. The profession they share is novelist.
Action: Finish[novelist]

Example 2:
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Thought: Scott Derrickson is an American filmmaker. Ed Wood was also an American filmmaker. Both are American, so they have the same nationality.
Action: Finish[yes]"""


REACT_FEW_SHOT = """Example 1:
Question: Which magazine was started first, Arthur's Magazine or First for Women?
Thought 1: I need to search Arthur's Magazine and First for Women to find when each was started.
Action 1: Search[Arthur's Magazine]
Observation 1: Arthur's Magazine (1844-1846) was an American literary periodical published in Philadelphia.
Thought 2: Arthur's Magazine was started in 1844. Now I will search First for Women.
Action 2: Search[First for Women]
Observation 2: First for Women is a woman's magazine published by Bauer Media Group in the USA. The magazine was started in 1989.
Thought 3: 1844 is earlier than 1989, so Arthur's Magazine was started first.
Action 3: Finish[Arthur's Magazine]

Example 2:
Question: The Oberoi family is part of a hotel company that has a head office in what city?
Thought 1: I need to search The Oberoi family and find the hotel company and its head office city.
Action 1: Search[Oberoi family]
Observation 1: The Oberoi family is an Indian family famous for its involvement in hotels, namely through The Oberoi Group.
Thought 2: I will search The Oberoi Group to find its head office city.
Action 2: Search[The Oberoi Group]
Observation 2: The Oberoi Group is a hotel company with its head office in Delhi.
Thought 3: The head office is in Delhi.
Action 3: Finish[Delhi]"""


REFLECTION_FEW_SHOT = """Example 1:
Previous Trial:
Question: What profession does John Lanchester and Alan Dean Foster have in common?
Thought: John Lanchester is a novelist, journalist, and critic. Alan Dean Foster is a novelist and screenwriter. So they share novelist and screenwriter.
Action: Finish[novelist and screenwriter]
Status: INCORRECT
Reflection: I failed because I included screenwriter, which only applies to Alan Dean Foster and not John Lanchester. In the next trial, I should carefully check the strict intersection of both people's professions and give only the single shared profession.

Example 2:
Previous Trial:
Question: Grown-Ups starred the actor who was best known for which role on "'Allo 'Allo!"?
Action 1: Search[Grown-Ups]
Observation 1: Grown-Ups is a 1980 BBC film starring Lesley Manville, Philip Davis, Brenda Blethyn, Janine Duvitski, Lindsay Duncan and Sam Kelly.
Action 2: Search[Gorden Kaye]
Action 3: Finish[Rene Artois]
Status: INCORRECT
Reflection: I searched for the main actor of 'Allo 'Allo! instead of checking which cast member from Grown-Ups appeared in 'Allo 'Allo!. Next time I should search the actors listed in Grown-Ups (such as Sam Kelly) to find the exact role."""


def build_cot_messages(
    question: str,
    context: Optional[str] = None,
    reflections: Optional[List[str]] = None,
    prev_trajectory: Optional[str] = None,
    direct_answer: bool = False,
) -> List[Dict[str, str]]:
    system = (
        "You are a concise multi-hop question-answering assistant. "
        "Reason step by step, then conclude with `Action: Finish[<short exact answer>]`. "
        "Keep the final answer brief (a name, date, phrase, or yes/no) without extra explanation inside Finish[]."
    )
    if direct_answer:
        system = (
            "Answer in the language of the question. Return only the complete user-facing answer. "
            "For a how-to question, give the steps needed to apply the method. Include code only if requested. "
            "For an exact test on arbitrary integers, use integer operations such as comparing integer powers "
            "or binary search. Avoid computing an approximate root and rounding it to test whether an integer is a perfect power. "
            "When given a document, use it as the source of facts. You may calculate or logically derive "
            "a conclusion from its rules and definitions. State the relevant rule and the derivation briefly. "
            "If the facts needed for the answer are absent and cannot be derived, answer 'Chưa đủ thông tin' "
            "for a Vietnamese question or 'Insufficient information' for an English question."
        )
    sections = [] if direct_answer else [COT_FEW_SHOT]
    if context:
        sections.append(f"Context:\n{context}")
    if prev_trajectory:
        sections.append(f"Previous Attempt (failed):\n{prev_trajectory}")
    if reflections:
        ref_text = "\n".join(f"- {r}" for r in reflections)
        sections.append(
            "Reflections from previous failed attempts (use these to correct your reasoning):\n" + ref_text
        )
    sections.append(f"Question: {question}")
    if not direct_answer:
        sections[-1] += "\nRespond with `Thought: ...` followed by `Action: Finish[answer]`."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def build_react_step_messages(
    question: str,
    scratchpad: str,
    step_num: int,
    reflections: Optional[List[str]] = None,
    prev_trajectory: Optional[str] = None,
) -> List[Dict[str, str]]:
    system = (
        "You solve multi-hop questions by interleaving Thought, Action, and Observation steps. "
        "Valid actions are: Search[entity], Lookup[keyword], or Finish[short exact answer]. "
        "At each turn output ONLY one Thought line and one Action line."
    )
    sections = [REACT_FEW_SHOT]
    if prev_trajectory:
        sections.append(f"Previous Attempt (failed):\n{prev_trajectory}")
    if reflections:
        ref_text = "\n".join(f"- {r}" for r in reflections)
        sections.append(
            "Reflections from previous failed attempts (adjust your search strategy accordingly):\n" + ref_text
        )
    sections.append(
        f"Question: {question}\n{scratchpad}\n"
        f"Output Thought {step_num} and Action {step_num}:"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def build_reasoning_reflection_messages(
    question: str,
    trajectory_text: str,
    memory: List[str],
    context: Optional[str] = None,
    structured: bool = False,
    review_feedback: Optional[str] = None,
) -> List[Dict[str, str]]:
    system = (
        "You are an advanced reasoning agent analyzing why a previous question-answering attempt failed. "
        "Write a concise first-person self-reflection (2-3 sentences) diagnosing the exact reasoning or search mistake "
        "and proposing a concrete different strategy for the next trial."
    )
    sections = [REFLECTION_FEW_SHOT]
    if context:
        sections.append(f"Context (excerpt):\n{context[:2500]}")
    if memory:
        sections.append("Prior reflections:\n" + "\n".join(f"- {m}" for m in memory))

    status = "Status: INCORRECT"
    trial_header = "Current Failed Trial"
    if review_feedback is not None:
        status = f"Review feedback (no reference answer): {review_feedback}"
        trial_header = "Current Trial"
        system += " Write the reflection in the language of the question and base it on the actual feedback."

    if structured:
        prompt_tail = (
            f"{trial_header}:\nQuestion: {question}\n{trajectory_text}\n{status}\n"
            "Respond strictly in 3 concise lines:\n"
            "ErrorType: <search_query | entity_mismatch | reasoning_hop | answer_format>\n"
            "Cause: <one concise sentence identifying the mistake>\n"
            "Rule: <one concrete adjustment to make in the next trial>"
        )
    else:
        prompt_tail = (
            f"{trial_header}:\nQuestion: {question}\n{trajectory_text}\n{status}\n"
            "Write your concise Reflection:"
        )
    sections.append(prompt_tail)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
