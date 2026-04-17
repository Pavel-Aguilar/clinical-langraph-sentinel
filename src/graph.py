from langgraph.graph import StateGraph, END
from src.state import GraphState
from src.agents.generator import generate_node
from src.agents.critic import critic_node


def retrieve_node(state: GraphState) -> GraphState:
    """Retrieves clinical guidelines. Simulates a ChromaDB vector store."""
    print("--- RAG NODE: Retrieving Clinical Guidelines ---")
    
    mock_guideline = (
        "EULAR/ACR 2019 CRITERIA FOR LUPUS (SLE): "
        "Entry criterion: ANA >= 1:80. "
        "If ANA is Negative, SLE CANNOT be diagnosed, regardless "
        "of clinical symptoms or other positive antibodies like anti-dsDNA."
    )
    
    return {"retrieved_guidelines": [mock_guideline]}


def router_function(state: GraphState) -> str:
    """Decides the next node based on the validation result"""
    iterations = state.get("iteration_count", 0)
    passed = state.get("audit_result", {}).get("passed", False)
    
    if passed:
        print("--- AUDIT SUCCESSFUL: Proceeding to Human Approval ---")
        return "approve"
    else:
        if iterations >= 2:  # Limit of 3 attempts (0, 1, 2)
            print("--- ITERATION LIMIT REACHED ---")
            state["warning_flag"] = True
            return "approve"
        
        print("--- AUDIT FAILED: Returning to Generator ---")
        state["iteration_count"] = iterations + 1
        return "regenerate"


def human_approval_node(state: GraphState) -> GraphState:
    print("--- HUMAN-IN-THE-LOOP NODE ---")
    return state


# Compile the graph
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("critic", critic_node)
workflow.add_node("human_approval", human_approval_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "critic")

workflow.add_conditional_edges(
    "critic",
    router_function,
    {
        "regenerate": "generate",
        "approve": "human_approval"
    }
)

workflow.add_edge("human_approval", END)

app = workflow.compile()
