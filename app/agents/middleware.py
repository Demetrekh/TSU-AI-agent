"""Middleware added to every agent built with `create_agent` (see graph.py).

- before the agent runs: records it as the conversation's `active_agent`
- every model call: adds the dynamic part of the system prompt (built from state), disables
  parallel tool calls (one transfer at a time), and tags the reply with the agent's name
  (`response_metadata["agent"]`, used by the runner's trace; never sent to the provider)
- after the agent finishes: turns a structured response (tutor / exercises) into a chat message
  and clears it, so it never leaks into the next turn
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from app.agents.state import AgentNodeState
from app.agents.structured import to_message

PromptExtra = Callable[[dict[str, Any]], str]


class AgentNodeMiddleware(AgentMiddleware[AgentNodeState]):
    state_schema = AgentNodeState

    def __init__(self, agent: str, prompt_extra: PromptExtra | None = None) -> None:
        super().__init__()
        self.agent = agent
        self.prompt_extra = prompt_extra

    # ------------------------------------------------------------------ agent start / end

    def before_agent(self, state: AgentNodeState, runtime) -> dict[str, Any] | None:
        return {"active_agent": self.agent}

    async def abefore_agent(self, state: AgentNodeState, runtime) -> dict[str, Any] | None:
        return self.before_agent(state, runtime)

    def after_agent(self, state: AgentNodeState, runtime) -> dict[str, Any] | None:
        response = state.get("structured_response")
        if response is None:
            return None
        message, update = to_message(self.agent, response)
        return {"messages": [message], "structured_response": None, **update}

    async def aafter_agent(self, state: AgentNodeState, runtime) -> dict[str, Any] | None:
        return self.after_agent(state, runtime)

    # ------------------------------------------------------------------ model calls

    def _prepare(self, request: ModelRequest) -> ModelRequest:
        overrides: dict[str, Any] = {"model_settings": {**request.model_settings, "parallel_tool_calls": False}}
        extra = self.prompt_extra(request.state) if self.prompt_extra else ""
        if extra:
            base = request.system_message.content if request.system_message else ""
            overrides["system_message"] = SystemMessage(content=f"{base}\n\n{extra}".strip())
        return request.override(**overrides)

    def _tag(self, response: Any) -> Any:
        messages = response.result if isinstance(response, ModelResponse) else [response]
        for message in messages:
            if isinstance(message, AIMessage):
                message.response_metadata["agent"] = self.agent
        return response

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> Any:
        return self._tag(handler(self._prepare(request)))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> Any:
        return self._tag(await handler(self._prepare(request)))
