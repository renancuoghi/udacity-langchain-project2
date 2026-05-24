import os
from datetime import datetime
from typing import Any, Dict
from typing_extensions import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from tools import TOOL_KIT

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


class Agent:
    def __init__(self, instructions:str, model:str="gpt-4o-mini"):
        self.instructions = instructions
        self.model = model
        self.graph = None
        self.initialization_error = None
        self.llm = None

        try:
            api_key = os.getenv("VOCAREUM_API_KEY") or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Missing VOCAREUM_API_KEY or OPENAI_API_KEY in environment.")

            base_url = os.getenv("OPENAI_BASE_URL")
            if not base_url and os.getenv("VOCAREUM_API_KEY"):
                base_url = "https://openai.vocareum.com/v1"

            self.llm = ChatOpenAI(
                model=model,
                temperature=0.0,
                base_url=base_url,
                api_key=api_key
            )

            self.graph = self._build_graph()
        except Exception as e:
            self.initialization_error = str(e)

    def _assistant_node(self, state: AgentState) -> Dict[str, Any]:
        bound_llm = self.llm.bind_tools(TOOL_KIT)
        messages = [SystemMessage(content=self.instructions)] + state["messages"]
        response = bound_llm.invoke(messages)
        return {"messages": [response]}

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("assistant", self._assistant_node)
        builder.add_node("tools", ToolNode(TOOL_KIT))
        builder.add_edge(START, "assistant")
        builder.add_conditional_edges("assistant", tools_condition)
        builder.add_edge("tools", "assistant")
        return builder.compile()

    def invoke(self, question: str, context: str = None) -> Dict[str, Any]:
        """
        Ask the Energy Advisor a question about energy optimization.
        
        Args:
            question (str): The user's question about energy optimization
            context (str): Optional extra context such as user location
        
        Returns:
            Dict[str, Any]: The agent response object including messages
        """
        if self.initialization_error:
            return {
                "messages": [
                    AIMessage(
                        content=f"Agent initialization failed: {self.initialization_error}"
                    )
                ]
            }

        try:
            messages = []
            runtime_context = f"Current local datetime: {datetime.now().isoformat()}"
            if context:
                runtime_context = f"{runtime_context}\n{context}"

            messages.append(SystemMessage(content=runtime_context))
            messages.append(HumanMessage(content=question))

            response = self.graph.invoke({"messages": messages})
            return response
        except Exception as e:
            return {
                "messages": [
                    AIMessage(
                        content=f"I ran into an issue while processing the request: {str(e)}"
                    )
                ]
            }

    def get_agent_tools(self):
        """Get list of available tools for the Energy Advisor"""
        return [t.name for t in TOOL_KIT]
