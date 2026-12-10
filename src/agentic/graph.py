"""The original LangGraph topology, built only on explicit initialization."""

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver


def build_graph(context):
    """Compile the existing nodes and conditional edges with fresh in-memory state."""
    tools_node = ToolNode([context.search_lesson_material])
    builder = StateGraph(context.State)
    builder.add_node('intent_router', context.measured_node('intent_router', context.intent_router_node))
    builder.add_node('question_rewriter', context.measured_node('question_rewriter', context.question_rewriter_node))
    builder.add_node('rag_tool_call', context.measured_node('rag_tool_call', context.rag_tool_call_node))
    builder.add_node('tools', context.measured_node('tools', tools_node))
    builder.add_node('structured_answer', context.measured_node('structured_answer', context.structured_answer_node))
    builder.add_node('citation_validation', context.measured_node('citation_validation', context.citation_validation_node))
    builder.add_node('semantic_validation', context.measured_node('semantic_validation', context.semantic_validation_node))
    builder.add_node('answer_quality', context.measured_node('answer_quality', context.answer_quality_node))
    builder.add_node('repair_answer', context.measured_node('repair_answer', context.repair_answer_node))
    builder.add_node('final_response', context.measured_node('final_response', context.final_response_node))
    builder.add_node('conversational_response', context.measured_node('conversational_response', context.conversational_response_node))
    builder.add_node('out_of_scope_response', context.measured_node('out_of_scope_response', context.out_of_scope_node))
    builder.add_edge(START, 'intent_router')
    builder.add_conditional_edges(
        'intent_router',
        context.route_by_intent,
        {
            'lesson': 'question_rewriter',
            'conversational': 'conversational_response',
            'out_of_scope': 'out_of_scope_response',
        },
    )
    builder.add_edge('question_rewriter', 'rag_tool_call')
    builder.add_edge('rag_tool_call', 'tools')
    builder.add_edge('tools', 'structured_answer')
    builder.add_edge('structured_answer', 'citation_validation')
    builder.add_conditional_edges(
        'citation_validation',
        context.route_after_structural_validation,
        {
            'semantic_validation': 'semantic_validation',
            'final_response': 'final_response',
        },
    )
    builder.add_conditional_edges(
        'semantic_validation',
        context.route_after_semantic_validation,
        {
            'repair_answer': 'repair_answer',
            'answer_quality': 'answer_quality',
            'final_response': 'final_response',
        },
    )
    builder.add_conditional_edges(
        'repair_answer',
        context.route_after_repair,
        {
            'citation_validation': 'citation_validation',
            'final_response': 'final_response',
        },
    )
    builder.add_edge('answer_quality', 'final_response')
    builder.add_edge('final_response', END)
    builder.add_edge('conversational_response', END)
    builder.add_edge('out_of_scope_response', END)
    memory = InMemorySaver()
    graph = builder.compile(checkpointer=memory)
    return graph
