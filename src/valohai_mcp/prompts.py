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

    @mcp.prompt
    def run_step(step: str = "", parameters: str = "") -> str:
        """Run a step of this repository on Valohai, follow it, and report on it when it finishes."""
        what = f"the step {step!r}" if step else "the step I want (ask me if it isn't clear which)"
        values = f" with {parameters}" if parameters else ""
        return (
            f"Run {what}{values} of this repository on Valohai. Read the repository's remote with `git remote get-url "
            "origin` and its branch with `git branch --show-current`, and find the Valohai project with find_project; "
            "if the remote has credentials in it (https://user:token@…), remove them first. "
            "If the remote is unlinked, show the suggested project settings and their reasons. Create a project "
            "only after I approve. When setup is ready, use the returned project ID with the branch or commit I "
            "requested (otherwise my current branch). The default-branch check does not choose the run revision. "
            "Check for unpushed changes: Valohai runs only pushed commits. Call start_execution with dry_run=true "
            "and show me the project, commit, step, environment and parameters; start it only after I confirm, with "
            "the commit hash and environment from the dry run. Then follow it with get_execution_status every "
            "minute or so, telling me briefly how it goes, and calling again right away while log.more is true. "
            "When it has finished and its log is read, summarize get_execution_report: the outcome, the key metrics, "
            "the time and the cost, and anything the usage hints say. Include the link to the execution."
        )
