"""Tools the agent can call."""


class ToolError(Exception):
    """An expected failure whose message is safe to pass back to the model."""