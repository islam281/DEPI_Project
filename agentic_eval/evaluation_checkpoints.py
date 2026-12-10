"""Preserve actual LangGraph conversation messages across evaluation batches."""

from langchain_core.messages import messages_from_dict, messages_to_dict


def encode_evaluation_state(state: dict) -> dict:
    """Encode a state without losing message IDs or tool-call associations.

    The caller owns storage and credential redaction. This function performs
    no retrieval, generation, file writes or approval of the saved answer.
    """
    values = {key: value for key, value in state.items() if key != "messages"}
    return {
        "format_version": 1,
        "values": values,
        "messages": messages_to_dict(list(state.get("messages") or [])),
    }


def decode_evaluation_state(payload: dict) -> dict:
    """Restore typed messages so tool responses still match their original calls."""
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported evaluation checkpoint format")
    values = dict(payload["values"])
    values["messages"] = messages_from_dict(payload["messages"])
    return values
