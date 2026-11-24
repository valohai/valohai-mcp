from fastmcp import FastMCP


def register(mcp: FastMCP) -> None:
    @mcp.prompt
    def explain_latest_failure() -> str:
        """Find my latest failed execution and explain what happened."""
        return (
            "Find my latest failed Valohai execution with the get_execution_failure_details tool and explain what "
            "happened. Start with the root cause in one or two sentences, quoting the decisive log lines. Then say "
            "whether it is a problem in the code, the parameters or inputs, the image or environment, or the "
            "platform, and suggest a concrete fix. Include the link to the execution."
        )
