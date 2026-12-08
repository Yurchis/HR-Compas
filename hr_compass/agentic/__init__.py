"""Agentic RAG with memory: the HR assistant decides when and how to search, remembers the employee
between conversations, keeps its context within a budget and checks its answer before the employee sees it.

    memory.py    long-term memory: facts the employee told, rules from feedback, past sessions; "forget me"
    context.py   what goes into one request, in which order, within a token budget
    search.py    the agentic search tool (English queries, relevance grading) and read_document
    critic.py    citations, a search behind every rule, numbers no tool returned
    agent.py     one turn: the model, the tools, the critic; end of session -> an episode
    evaluate.py  multi-session scenarios (evals/agentic/scenarios.json) and their checks
"""
