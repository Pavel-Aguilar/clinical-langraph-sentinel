from pydantic import BaseModel, Field
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from src.state import GraphState
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Pydantic schema integrated directly here
class AuditResult(BaseModel):
    """Structured output for the Critic Agent"""
    passed: bool = Field(description="True if the diagnosis meets all clinical criteria")
    violated_criteria: List[str] = Field(
        default_factory=list,
        description="List of clinical criteria that were violated"
    )
    feedback: str = Field(description="Corrective feedback for diagnosis regeneration")


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    convert_system_message_to_human=True,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)
critic_llm = llm.with_structured_output(AuditResult)


def critic_node(state: GraphState) -> GraphState:
    """Validates the proposed diagnosis against clinical criteria"""
    print("--- CRITIC NODE: Auditing diagnosis ---")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict Medical Auditor. Review the proposed diagnosis against the guidelines. If the diagnosis is Lupus and ANA is negative, you MUST fail the audit."),
        ("human", "Proposed Diagnosis: {diagnosis}\n\nPatient Labs: {labs}\n\nGuidelines: {guidelines}")
    ])
    
    chain = prompt | critic_llm
    evaluation = chain.invoke({
        "diagnosis": state["diagnostic_output"],
        "labs": state["clinical_case"]["immunology"],
        "guidelines": "\n".join(state.get("retrieved_guidelines", []))
    })
    
    return {"audit_result": evaluation.model_dump()}
