"""HR Compass over MCP: the server that gives any MCP host the HR tools and documents of one employee,
and the host that runs the HR agents' loop on top of it.

    server.py   MCPServer "hr-compass": 9 tools, 3 resources, 1 prompt; the employee is fixed at start-up
    host.py     an MCP client: tools/list -> chat API tools, tools/call with errors as text, elicitation -> the person
"""
