from langchain.agents import create_agent
from langchain_core.tools import tool
c

import os


# 1. 初始化 DeepSeek 模型
llm = ChatOpenAI(
    model="deepseek-chat", # 或者 deepseek-reasoner
    openai_api_key=(os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")),
    openai_api_base="https://api.deepseek.com/v1",
    temperature=0.7
)

# 1. 定义一个简单的工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气"""
    # 这里可以替换为真实的API调用
    return f"{city}的天气是晴朗的，温度25°C。"

@tool
def get_company_info(company: str) -> str:
    """获取指定公司的信息"""
    # 这里可以替换为真实的API调用
    return f"{company}的法人是Simon。"


# 2. 创建工具列表
tools = [get_weather, get_company_info]

# 3. 构建 Agent（使用 system_prompt 作为 system 消息）
graph = create_agent(llm, tools, system_prompt="你是一个有用的助手。")

# 4. 运行 Agent（通过 stream 获取执行结果）
inputs = {"messages": [{"role": "user", "content": "请问亚信数字（南京）这家公司的法人现在是谁？"}]}
for chunk in graph.stream(inputs, stream_mode="updates"):
    print(chunk)