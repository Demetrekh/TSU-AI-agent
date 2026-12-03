"""The multi-agent LangGraph.

Parent graph
    START --(route by state.active_agent, default "general")--> general | subject_chooser | course_info

Each agent node is a compiled subgraph (a ReAct loop):
    model --(tool calls?)--> tools --> model ... --> END

Transfer tools (see handoff.py) exit the subgraph with `Command(graph=PARENT, goto=<agent>)`,
so the target agent runs next in the same turn. `active_agent` is checkpointed per thread,
so the next user message goes straight to whichever agent last had the conversation.
A new thread always starts with the general agent.
"""

from collections.abc import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agents import tools as data_tools
from app.agents.handoff import create_handoff_tool
from app.agents.prompts import COURSE_INFO_PROMPT, GENERAL_PROMPT, SUBJECT_CHOOSER_PROMPT
from app.agents.state import AGENTS, COURSE_INFO, GENERAL, SUBJECT_CHOOSER, AgentState
from app.config import get_settings
from app.llm import get_chat_model

ModelFactory = Callable[[str], BaseChatModel]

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
    "learn, or about a course's prerequisites.",
)


def build_agent_subgraph(
    name: str, prompt: str, tools: Sequence[BaseTool], model: BaseChatModel
) -> CompiledStateGraph:
    llm = model.bind_tools(tools, parallel_tool_calls=False).with_config(metadata={"agent": name})

    async def call_model(state: AgentState, config: RunnableConfig) -> dict:
        response = await llm.ainvoke([SystemMessage(content=prompt), *state["messages"]], config)
        # Tag which agent produced the message (response_metadata is not sent back to the API).
        response.response_metadata["agent"] = name
        return {"messages": [response], "active_agent": name}

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(list(tools)))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile(name=name)


def route_to_active_agent(state: AgentState) -> str:
    agent = state.get("active_agent")
    return agent if agent in AGENTS else GENERAL


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    model_factory: ModelFactory = get_chat_model,
) -> CompiledStateGraph:
    """Build the parent graph. `model_factory(agent_name)` is injectable for tests."""
    settings = get_settings()
    agents = {
        GENERAL: (
            GENERAL_PROMPT,
            [transfer_to_subject_chooser, transfer_to_course_info],
        ),
        SUBJECT_CHOOSER: (
            SUBJECT_CHOOSER_PROMPT.format(recommendation_count=settings.recommendation_count),
            [
                data_tools.recommend_courses,
                data_tools.get_eligible_courses,
                data_tools.get_passed_subjects,
                data_tools.get_student_profile,
                data_tools.get_course_details,
                transfer_to_course_info,
                transfer_to_general,
            ],
        ),
        COURSE_INFO: (
            COURSE_INFO_PROMPT,
            [
                data_tools.search_courses,
                data_tools.get_course_details,
                transfer_to_subject_chooser,
                transfer_to_general,
            ],
        ),
    }

    builder = StateGraph(AgentState)
    for name, (prompt, tools) in agents.items():
        subgraph = build_agent_subgraph(name, prompt, tools, model_factory(name))
        builder.add_node(name, subgraph, destinations=tuple(a for a in AGENTS if a != name))
    builder.add_conditional_edges(START, route_to_active_agent, list(AGENTS))
    return builder.compile(checkpointer=checkpointer)
