"""Build the robot MCP service without loading HTTP dependencies in native workers.

Schemas define the wire contracts, metadata describes native capabilities, and
control executes actions and encodes observations in the simulator subprocess.
"""

__all__ = ["build_mcp"]


def build_mcp(*, environment, bind_host, token, call_environment, get_environment_info, on_tool_call=None, on_session_end=None):
    """Build an unstarted service from an async operation and a metadata callback.

    The caller owns episode state, operation serialization and native processes;
    the service owns HTTP transport, authentication and MCP sessions.
    """
    from .server import MCPServer

    return MCPServer(environment=environment, bind_host=bind_host, token=token,
                     call_environment=call_environment, get_environment_info=get_environment_info,
                     on_tool_call=on_tool_call, on_session_end=on_session_end)
