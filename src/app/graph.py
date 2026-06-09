from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import create_react_agent

from app.config import Settings
from app.state import ShoppingState
from app.data_access import ShoppingDataStore, build_data_tools
from provider import get_chat_model
from rag.embeddings import SentenceTransformerEmbeddings
from rag.vector_store import ChromaPolicyStore
from app.prompts import SUPERVISOR_PROMPT, POLICY_WORKER_PROMPT, DATA_WORKER_PROMPT, RESPONSE_WORKER_PROMPT


class SupervisorDecision(BaseModel):
    status: Literal["ok", "clarification_needed"] = Field(description="Status of the routing decision")
    needs_policy: bool = Field(description="Whether the policy worker is needed")
    needs_data: bool = Field(description="Whether the data worker is needed")
    clarification_question: str | None = Field(default=None, description="The clarification question if status is clarification_needed")

class PolicyResult(BaseModel):
    status: str = Field(description="ok or not_found")
    summary: str = Field(description="Summary of the policy in Vietnamese")
    facts: list[str] = Field(description="List of facts found")
    citations: list[str] = Field(description="List of citations")

class DataResult(BaseModel):
    status: str = Field(description="ok, not_found, or clarification_needed")
    summary: str = Field(description="Summary of the data found")
    facts: list[str] = Field(description="List of facts found")
    missing_fields: list[str] = Field(description="Missing fields if any")
    not_found_entities: list[str] = Field(description="Entities not found if any")


class ShoppingAssistant:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.load()

        self.chat_model = get_chat_model(self.settings)
        
        self.data_store = ShoppingDataStore(self.settings.orders_path)
        self.data_tools = build_data_tools(self.data_store)
        
        self.embedding_model = SentenceTransformerEmbeddings(self.settings.embedding_model_name)
        self.policy_store = ChromaPolicyStore(
            persist_directory=self.settings.chroma_dir,
            embedding_model=self.embedding_model
        )
        
        @tool
        def search_policy(query: str) -> list[dict[str, Any]]:
            """Search the policy knowledge base for relevant chunks."""
            return self.policy_store.search(query, top_k=self.settings.top_k)
            
        self.policy_tools = [search_policy]
        self.graph = self.build_graph()

    def build_graph(self) -> Any:
        workflow = StateGraph(ShoppingState)
        
        def supervisor_node(state: ShoppingState) -> ShoppingState:
            llm_with_struct = self.chat_model.with_structured_output(SupervisorDecision)
            messages = [
                SystemMessage(content=SUPERVISOR_PROMPT),
                HumanMessage(content=state["question"])
            ]
            decision = llm_with_struct.invoke(messages)
            
            route = {
                "status": decision.status,
                "needs_policy": decision.needs_policy,
                "needs_data": decision.needs_data,
                "clarification_question": decision.clarification_question
            }
            return {"route": route, "trace": [{"node": "supervisor", "output": route}]}

        def worker_1_policy_node(state: ShoppingState) -> ShoppingState:
            agent = create_react_agent(self.chat_model, tools=self.policy_tools)
            messages = [
                SystemMessage(content=POLICY_WORKER_PROMPT),
                HumanMessage(content=state.get("question", ""))
            ]
            result = agent.invoke({"messages": messages})
            last_message = result["messages"][-1].content
            
            llm_struct = self.chat_model.with_structured_output(PolicyResult)
            parsed = llm_struct.invoke(f"Extract policy information exactly into JSON format from this text: {last_message}")
            
            policy_res = parsed.model_dump()
            return {"policy_result": policy_res, "trace": [{"node": "policy_worker", "output": policy_res}]}

        def worker_2_data_node(state: ShoppingState) -> ShoppingState:
            agent = create_react_agent(self.chat_model, tools=self.data_tools)
            messages = [
                SystemMessage(content=DATA_WORKER_PROMPT),
                HumanMessage(content=state.get("question", ""))
            ]
            result = agent.invoke({"messages": messages})
            last_message = result["messages"][-1].content
            
            llm_struct = self.chat_model.with_structured_output(DataResult)
            parsed = llm_struct.invoke(f"Extract data information exactly into JSON format from this text: {last_message}")
            
            data_res = parsed.model_dump()
            return {"data_result": data_res, "trace": [{"node": "data_worker", "output": data_res}]}

        def worker_3_response_node(state: ShoppingState) -> ShoppingState:
            messages = [
                SystemMessage(content=RESPONSE_WORKER_PROMPT),
                HumanMessage(content=f"Question: {state.get('question', '')}\nRoute: {state.get('route')}\nPolicy: {state.get('policy_result')}\nData: {state.get('data_result')}")
            ]
            result = self.chat_model.invoke(messages)
            return {"final_answer": result.content, "trace": [{"node": "response_worker", "output": result.content}]}

        workflow.add_node("supervisor", supervisor_node)
        workflow.add_node("worker_1_policy", worker_1_policy_node)
        workflow.add_node("worker_2_data", worker_2_data_node)
        workflow.add_node("worker_3_response", worker_3_response_node)

        def route_from_supervisor(state: ShoppingState) -> list[str]:
            route = state.get("route", {})
            if route.get("status") == "clarification_needed":
                return ["worker_3_response"]
            
            next_nodes = []
            if route.get("needs_policy"):
                next_nodes.append("worker_1_policy")
            if route.get("needs_data"):
                next_nodes.append("worker_2_data")
                
            if not next_nodes:
                return ["worker_3_response"]
            return next_nodes

        workflow.add_edge(START, "supervisor")
        workflow.add_conditional_edges("supervisor", route_from_supervisor, ["worker_1_policy", "worker_2_data", "worker_3_response"])
        workflow.add_edge("worker_1_policy", "worker_3_response")
        workflow.add_edge("worker_2_data", "worker_3_response")
        workflow.add_edge("worker_3_response", END)

        return workflow.compile()

    def ask(
        self,
        question: str,
        trace_file: Path | None = None,
        rebuild_index: bool = False,
    ) -> dict[str, Any]:
        if rebuild_index:
            self.policy_store.ensure_index(self.settings.policy_path)
            
        initial_state = {"question": question, "trace": []}
        final_state = self.graph.invoke(initial_state)
        
        if trace_file:
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            with open(trace_file, 'w', encoding='utf-8') as f:
                json.dump(final_state.get("trace", []), f, ensure_ascii=False, indent=2)
                
        return final_state

    def run_batch(
        self,
        test_file: Path,
        output_dir: Path,
        rebuild_index: bool = False,
    ) -> dict[str, Any]:
        if rebuild_index:
            self.policy_store.ensure_index(self.settings.policy_path)
            
        with open(test_file, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
            
        results = []
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for i, item in enumerate(test_data):
            question = item.get("question", "")
            trace_path = output_dir / f"trace_{i}.json"
            
            try:
                state = self.ask(question, trace_file=trace_path, rebuild_index=False)
                results.append({
                    "question": question,
                    "final_answer": state.get("final_answer"),
                    "trace_file": str(trace_path)
                })
            except Exception as e:
                results.append({
                    "question": question,
                    "error": str(e)
                })
                
        summary_path = output_dir / "summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            
        return {"summary_file": str(summary_path), "results": results}
