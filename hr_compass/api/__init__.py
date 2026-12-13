"""The HTTP API of HR Compass: the agentic assistant behind FastAPI, for the UI and other clients.

A second composition root next to the CLI: it wires the same agent, search and memory, plus Redis (memory,
conversations, cache, limits, pending actions, batch jobs) and the arq worker. See api/app.py.
"""
