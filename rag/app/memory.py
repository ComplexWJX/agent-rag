import os
from typing import NotRequired, TypedDict

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


class UserInfo(TypedDict):
    user_id: str
    content: str


class CustomState(AgentState):
    user_id: str
    user_info: NotRequired[UserInfo]


@tool
def get_user_info(runtime: ToolRuntime) -> Command:
    """Look up user info."""
    user_id = runtime.state["user_id"]
    content = "User is John Smith" if user_id == "user_123" else "Unknown user"
    return Command(update={
        "user_info": {"user_id": user_id, "content": content},
        "messages": [ToolMessage(
            content=content,
            name="get_user_info",
            tool_call_id=runtime.tool_call_id,
        )],
    })


@wrap_model_call
def reuse_user_info(request, handler):
    cached_info = request.state.get("user_info")
    if cached_info and cached_info["user_id"] == request.state["user_id"]:
        tools = [tool for tool in request.tools if tool != get_user_info]
        request = request.override(tools=tools)
    return handler(request)


def build_agent(model):
    return create_agent(
        model,
        tools=[get_user_info],
        state_schema=CustomState,
        middleware=[reuse_user_info],
        checkpointer=InMemorySaver(),
        system_prompt="For user information, reuse the lookup result already in this conversation.",
    )


def main():
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY"),
        openai_api_base="https://api.deepseek.com/v1",
        temperature=0.7,
    )
    agent = build_agent(llm)
    user_id = "user_123"
    config = {"configurable": {"thread_id": f"{user_id}:memory-demo"}}
    questions = (
        "look up user information",
#         "中国南京今天的天气怎么样？",
        "look up user information",
    )
    for question in questions:
        result = agent.invoke({
            "messages": [{"role": "user", "content": question}],
            "user_id": user_id,
        }, config=config)
        print(result["messages"][-1].content)

    calls = sum(
        isinstance(message, ToolMessage) and message.name == "get_user_info"
        for message in result["messages"]
    )
    print(f"get_user_info 调用次数: {calls}")


if __name__ == "__main__":
    main()
