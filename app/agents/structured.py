"""Structured replies of the tutor and exercises agents (LangChain `ToolStrategy` response formats).

The agent fills one of these models instead of writing free text. `to_message` turns it into a normal
chat message: Markdown `content` for plain chat UIs (widget, /chatdm, the LLM's own history) and
`response_metadata["data"]` for the tutor page, which renders explanation + code and exercise cards.
response_metadata is never sent to the LLM provider.
"""

from typing import Any, Literal

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

Level = Literal["beginner", "intermediate", "advanced"]


class TutorResponse(BaseModel):
    """Your complete reply to the student. Nothing else is shown, so write the whole answer here."""

    explanation: str = Field(
        description="The full answer in Markdown (paragraphs, lists, **bold**, `inline code`). "
        "Put a longer code example in `code`, not here."
    )
    code: str = Field(
        default="",
        description="One complete, runnable example for the explanation, raw code without Markdown fences. "
        "Empty when the topic needs no code.",
    )
    language: str = Field(default="", description="Language of `code`: python, cpp, java, sql, ... Empty if no code.")


class NewExercise(BaseModel):
    """Give the student exactly ONE new exercise."""

    title: str = Field(description="Short title of the exercise.")
    course_code: str = Field(default="", description="Code of the course the exercise belongs to, if known.")
    topic: str = Field(description="Syllabus topic the exercise practises.")
    level: Level = Field(description="Difficulty: beginner, intermediate or advanced.")
    task: str = Field(description="What the student must do, in Markdown. Clear and self-contained.")
    starter_code: str = Field(
        default="", description="Code the student starts from, raw without fences. Empty for non-coding exercises."
    )
    language: str = Field(default="", description="Language of the code: python, cpp, java, ... Empty if no code.")
    hint: str = Field(description="A hint that helps without giving the answer away.")
    solution: str = Field(
        description="Complete model solution (code or worked answer). Hidden from the student until they "
        "ask for it or submit an attempt."
    )


class AnswerReview(BaseModel):
    """Check the student's attempt at the current exercise."""

    verdict: Literal["correct", "partially_correct", "incorrect"]
    feedback: str = Field(
        description="Markdown feedback: what is right, what is wrong and why. Do not reveal the full "
        "solution unless the attempt is correct or the student asked for it."
    )
    next_step: str = Field(default="", description="One suggestion for what to try or learn next.")


class Reply(BaseModel):
    """Any other reply: ask what to practise, answer a question about the exercise, or show the
    solution when the student asks for it."""

    message: str = Field(description="The reply in Markdown; code in fenced blocks.")


EXERCISE_REPLIES = NewExercise | AnswerReview | Reply

_VERDICTS = {
    "correct": "✅ სწორია!",
    "partially_correct": "🟡 ნაწილობრივ სწორია.",
    "incorrect": "❌ ჯერ არ არის სწორი.",
}


def _fence(code: str, language: str) -> str:
    return f"```{language}\n{code.strip()}\n```" if code.strip() else ""


def _join(*parts: str) -> str:
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def to_message(agent: str, response: Any) -> tuple[AIMessage, dict[str, Any]]:
    """The chat message for a structured response, plus the state update that goes with it."""
    update: dict[str, Any] = {}
    if isinstance(response, TutorResponse):
        kind, data = "explanation", response.model_dump()
        content = _join(response.explanation, _fence(response.code, response.language))
    elif isinstance(response, NewExercise):
        kind = "exercise"
        update["exercise"] = response.model_dump()  # with the solution, for checking answers later
        data = response.model_dump(exclude={"solution"})
        content = _join(
            f"**{response.title}** ({response.level})",
            response.task,
            _fence(response.starter_code, response.language),
        )
    elif isinstance(response, AnswerReview):
        kind, data = "review", response.model_dump()
        content = _join(_VERDICTS[response.verdict], response.feedback, response.next_step)
    elif isinstance(response, Reply):
        kind, data = "message", response.model_dump()
        content = response.message
    else:  # unknown schema: show it as text rather than lose it
        kind, data, content = "message", None, str(response)

    message = AIMessage(content=content, response_metadata={"agent": agent, "kind": kind, "data": data})
    return message, update
