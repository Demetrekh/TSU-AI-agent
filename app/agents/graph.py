"""The multi-agent LangGraph.

Parent graph
    START --(route by state.active_agent, default "general")-->
        general | subject_chooser | course_info | tutor | exercises

Each agent node is a `create_agent` graph (model -> tools -> model ... loop) with its own prompt,
tools and `AgentNodeMiddleware` (see middleware.py). The tutor and exercises agents answer with a
structured response (structured.py) that the middleware turns into a chat message.

Transfer tools (see handoff.py) exit the agent with `Command(graph=PARENT, goto=<agent>)`, so the
target agent runs next in the same turn. `active_agent` is checkpointed per thread, so the next user
message goes straight to whichever agent last had the conversation. A new thread starts with the
general agent, unless the request names an agent (the tutor page does).
"""

from collections.abc import Callable, Sequence

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents import tools as data_tools
from app.agents.handoff import create_exercises_handoff_tool, create_handoff_tool
from app.agents.middleware import AgentNodeMiddleware, PromptExtra
from app.agents.prompts import (
    COURSE_INFO_PROMPT,
    EXERCISES_PROMPT,
    GENERAL_PROMPT,
    SUBJECT_CHOOSER_PROMPT,
    TUTOR_PROMPT,
    exercises_prompt_extra,
)
from app.agents.state import (
    AGENTS,
    COURSE_INFO,
    EXERCISES,
    GENERAL,
    SUBJECT_CHOOSER,
    TUTOR,
    AgentNodeState,
    AgentState,
)
from app.agents.structured import EXERCISE_REPLIES, TutorResponse
from app.config import get_settings
from app.llm import get_chat_model

ModelFactory = Callable[[str], BaseChatModel]

# The ToolMessage after a structured reply: the reply itself is in the tool call's arguments and in
# the chat message the middleware adds, so there is no need to repeat it.
_SHOWN = "Shown to the student."

transfer_to_general = create_handoff_tool(
    GENERAL, "Transfer to the general agent for greetings, general registration questions, or unrelated topics."
)
transfer_to_subject_chooser = create_handoff_tool(
    SUBJECT_CHOOSER,
    "Transfer to the subject chooser agent when the student wants to choose or register for subjects, "
    "wants recommendations, or asks which subjects they can take.",
)
transfer_to_course_info = create_handoff_tool(
    COURSE_INFO,
    "Transfer to the course info agent when the student asks what a course is about, what they will "
    "learn, or about a course's prerequisites, credits or assessment.",
)
transfer_to_tutor = create_handoff_tool(
    TUTOR,
    "Transfer to the tutor agent when the student wants a topic or concept from a course explained, "
    "or wants to learn or study course material.",
)
transfer_to_exercises = create_exercises_handoff_tool(
    EXERCISES,
    "Transfer to the exercises agent when the student wants exercises, practice tasks, homework or a quiz.",
)


def build_agent(
    name: str,
    prompt: str,
    tools: Sequence[BaseTool],
    model: BaseChatModel,
    response_format: ToolStrategy | None = None,
    prompt_extra: PromptExtra | None = None,
) -> CompiledStateGraph:
    return create_agent(
        model,
        list(tools),
        system_prompt=prompt,
        middleware=[AgentNodeMiddleware(name, prompt_extra)],
        response_format=response_format,
        state_schema=AgentNodeState,
        name=name,
    )


def route_to_active_agent(state: AgentState) -> str:
    agent = state.get("active_agent")
    return agent if agent in AGENTS else GENERAL


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    model_factory: ModelFactory = get_chat_model,
) -> CompiledStateGraph:
    """Build the parent graph. `model_factory(agent_name)` is injectable for tests."""
    settings = get_settings()
    course_tools = [data_tools.search_courses, data_tools.get_course_details]
    agents = {
        GENERAL: dict(
            prompt=GENERAL_PROMPT,
            tools=[transfer_to_subject_chooser, transfer_to_course_info, transfer_to_tutor, transfer_to_exercises],
        ),
        SUBJECT_CHOOSER: dict(
            prompt=SUBJECT_CHOOSER_PROMPT.format(recommendation_count=settings.recommendation_count),
            tools=[
                data_tools.recommend_courses,
                data_tools.get_eligible_courses,
                data_tools.get_passed_subjects,
                data_tools.get_student_profile,
                data_tools.get_course_details,
                transfer_to_course_info,
                transfer_to_general,
            ],
        ),
        COURSE_INFO: dict(
            prompt=COURSE_INFO_PROMPT,
            tools=[*course_tools, transfer_to_subject_chooser, transfer_to_tutor, transfer_to_exercises,
                   transfer_to_general],
        ),
        TUTOR: dict(
            prompt=TUTOR_PROMPT,
            tools=[*course_tools, transfer_to_exercises, transfer_to_course_info, transfer_to_subject_chooser,
                   transfer_to_general],
            response_format=ToolStrategy(TutorResponse, tool_message_content=_SHOWN),
        ),
        EXERCISES: dict(
            prompt=EXERCISES_PROMPT,
            tools=[*course_tools, transfer_to_tutor, transfer_to_general],
            response_format=ToolStrategy(EXERCISE_REPLIES, tool_message_content=_SHOWN),
            prompt_extra=exercises_prompt_extra,
        ),
    }

    builder = StateGraph(AgentState)
    for name, spec in agents.items():
        agent = build_agent(name, model=model_factory(name), **spec)
        builder.add_node(name, agent, destinations=tuple(a for a in AGENTS if a != name))
    builder.add_conditional_edges(START, route_to_active_agent, list(AGENTS))
    return builder.compile(checkpointer=checkpointer)
