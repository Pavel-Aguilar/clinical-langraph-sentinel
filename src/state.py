from typing import TypedDict, Optional, List
from operator import add
from typing_extensions import Annotated


class GraphState(TypedDict):
    """Shared state for the LangGraph workflow"""
    clinical_case: dict
    retrieved_guidelines: Annotated[List[str], add]
    diagnostic_output: Optional[dict]
    audit_result: Optional[dict]
    iteration_count: int
    human_approved: Optional[bool]
    warning_flag: bool
