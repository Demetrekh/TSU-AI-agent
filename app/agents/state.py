from langgraph.graph import MessagesState

GENERAL = "general"
SUBJECT_CHOOSER = "subject_chooser"
COURSE_INFO = "course_info"
AGENTS = (GENERAL, SUBJECT_CHOOSER, COURSE_INFO)


class AgentState(MessagesState):
    """Shared by the parent graph and every agent subgraph.

    active_agent: the agent that handles the next user turn (persisted per thread by the
        checkpointer, so a conversation stays with the agent it was handed to).
    student_id: the current student; injected into tools, never shown to the LLM as an argument.
    """

    active_agent: str
    student_id: str | None
