"""Who answers a question about a file's layout: the assistant that runs the skill. Nothing here goes
over the network (see shiftskill/questions.py)."""
from shiftskill import questions

ORCHESTRATOR_PROVIDER = COLUMN_LLM_PROVIDER = SPEC_LLM_PROVIDER = "assistant"
ORCHESTRATOR_MODEL_NAME = COLUMN_LLM_MODEL = SPEC_LLM_MODEL = "assistant"


def ask_model_json(system: str, user: str, **_options) -> str:
    return questions.ask(system, user)
