from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from src.state import GraphState
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Pydantic schema integrated directly here
class DiagnosticOutput(BaseModel):
    """Structured output for the Generator Agent"""
    diagnosis: str = Field(description="Name of the proposed diagnosis")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score of the diagnosis (0-1)")
    reasoning: str = Field(description="Detailed clinical reasoning based on laboratory results")


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
    convert_system_message_to_human=True,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)
structured_llm = llm.with_structured_output(DiagnosticOutput)


def generate_node(state: GraphState) -> GraphState:
    """Generates a preliminary diagnosis using an LLM"""
    print("--- GENERATOR NODE: Analyzing case ---")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert rheumatologist. Analyze the clinical case and guidelines. Generate a formal diagnosis."),
        ("human", "Clinical Case: {clinical_case}\n\nRelevant Guidelines: {guidelines}\n\nCurrent Iteration: {iterations}")
    ])
    
    chain = prompt | structured_llm
    result = chain.invoke({
        "clinical_case": state["clinical_case"],
        "guidelines": "\n".join(state.get("retrieved_guidelines", [])),
        "iterations": state.get("iteration_count", 0)
    })
    
    return {"diagnostic_output": result.model_dump()}
