import re
from dataclasses import dataclass
from typing import TypedDict
from urllib.parse import quote, urlsplit

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, ValohaiAPI
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings

SCAN_PAGE_SIZE = 100
MAX_SCAN_PAGES = 5
MAX_REPORTED_CANDIDATES = 5
HOSTED_GIT_DOMAINS = {"github.com", "gitlab.com", "bitbucket.org"}


class ProjectMatch(TypedDict):
    id: str
    name: str
    owner: str
    web_url: str
    repository_settings_url: str


@dataclass(frozen=True)
class NormalizedRemote:
    identity: str
    url: str
    namespace: str
    name: str
    git_suffix_aliases: bool


class _AmbiguousSCPRemote(ToolError):
    def __init__(self, authority: str, path: str) -> None:
        self.authority = authority
        self.path = path
        super().__init__(
            "PROJECT_REMOTE_AMBIGUOUS: The SCP-style path could be a repository namespace or relative to an SSH home. "
            "Ask for the credential-free HTTPS or explicit ssh:// clone URL (use /~/ for a home-relative path). "
            "Do not guess or create a project until the URL is clarified."
        )


def _scp_to_ssh_url(url: str) -> str:
    scp = re.fullmatch(r"((?:[\w.-]+@)?[\w.-]+):(.+)", url)
    if not scp or re.match(r"^[a-zA-Z]:/", url):
        raise ToolError("Pass a pushed SSH (git@host:path) or HTTPS remote URL.")
    authority, path = scp.groups()
    host = authority.rsplit("@", 1)[-1].lower()
    if not path.startswith(("/", "~")) and host not in HOSTED_GIT_DOMAINS:
        raise _AmbiguousSCPRemote(authority, path)
    return f"ssh://{authority}/{path.lstrip('/')}"


def normalize_remote(raw: str, *, stored: bool = False) -> NormalizedRemote:
    """Build a lookup identity without changing the URL sent to Valohai."""
    url = raw.strip().removeprefix("git+")
    if any(c.isspace() or ord(c) < 32 or c == "\\" for c in url):
        raise ToolError("Pass an SSH or HTTPS URL for a pushed repository, not a local path.")
    try:
        parts = urlsplit(url if "://" in url else _scp_to_ssh_url(url))
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ToolError("Invalid git remote host or port.") from None
    if parts.scheme not in {"ssh", "https"} or not host:
        raise ToolError("A pushed SSH or HTTPS remote URL with a host is required.")
    credentials = parts.password is not None or (parts.scheme == "https" and parts.username is not None)
    if not stored and (credentials or parts.query or parts.fragment):
        raise ToolError("The git remote contains credentials, a query or a fragment; pass a credential-free URL.")
    if ":" in host:
        host = f"[{host}]"
    if port is not None and port != (22 if parts.scheme == "ssh" else 443):
        host = f"{host}:{port}"
    path = parts.path.strip("/")
    if any(segment in {"", ".", ".."} for segment in path.split("/")):
        raise ToolError("The remote must contain a repository path.")
    ssh_user = parts.username if parts.scheme == "ssh" and not stored else None
    if ssh_user and not re.fullmatch(r"[\w.-]+", ssh_user):
        raise ToolError("Invalid SSH username; pass a credential-free URL.")
    name = path.rsplit("/", 1)[-1].removesuffix(".git")
    github = parts.hostname == "github.com"
    git_suffix_aliases = parts.hostname in HOSTED_GIT_DOMAINS
    locator = path.casefold() if github else path
    # Keep the `.git` suffix on a generic host: it may serve `path` and `path.git` as two repositories.
    identity = f"{host}/{locator.removesuffix('.git') if git_suffix_aliases else locator}"
    if not github and parts.scheme == "ssh" and path.startswith("~"):
        user = parts.username if path.startswith("~/") else None
        identity = f"ssh://{user + '@' if user else ''}{identity}"
    namespace = identity.rsplit("/", 1)[0]
    if not name:
        raise ToolError("The git remote must include a repository name.")
    return NormalizedRemote(
        identity,
        f"{parts.scheme}://{ssh_user + '@' if ssh_user else ''}{host}/{path}",
        namespace,
        name,
        git_suffix_aliases,
    )


def _stored_remote(url: str) -> NormalizedRemote | None:
    try:
        return normalize_remote(url, stored=True)
    except ToolError:
        return None


def _git_suffix_ambiguous(candidate: NormalizedRemote, remote: NormalizedRemote) -> bool:
    if candidate.git_suffix_aliases or remote.git_suffix_aliases:
        return False
    return candidate.identity + ".git" == remote.identity or remote.identity + ".git" == candidate.identity


def _ssh_home_user_ambiguous(candidate: NormalizedRemote, remote: NormalizedRemote) -> bool:
    # Only the lookup identity retains the stored SSH user; parse it so @ in the path is not a username.
    if not (candidate.identity.startswith("ssh://") and remote.identity.startswith("ssh://")):
        return False
    left, right = urlsplit(candidate.identity), urlsplit(remote.identity)
    return (
        left.path == right.path
        and left.path.startswith("/~/")
        and (left.hostname, left.port) == (right.hostname, right.port)
        and (left.username is None) != (right.username is None)
    )


def _could_match_ambiguous_remote(ambiguous: _AmbiguousSCPRemote, remote: NormalizedRemote) -> bool:
    user, _, host = ambiguous.authority.rpartition("@")
    requested_user = urlsplit(remote.url).username
    # An omitted SSH user may default to the other URL's user. Two explicit users remain distinct.
    home_authority = f"{user or requested_user}@{host}" if requested_user else host
    interpretations = (f"ssh://{ambiguous.authority}/{ambiguous.path}", f"ssh://{home_authority}/~/{ambiguous.path}")
    return any(
        (candidate := _stored_remote(url)) is not None
        and (candidate.identity == remote.identity or _git_suffix_ambiguous(candidate, remote))
        for url in interpretations
    )


def project_links(api: ValohaiAPI, project: JSONObject) -> tuple[str, str]:
    urls = project["urls"] or {}  # Valohai can return null when UI links are unavailable.
    display = (
        urls.get("display")
        or f"{api.base_url}/p/{quote(project['owner']['username'], safe='')}/{quote(project['name'], safe='')}/"
    )
    return display, urls.get("display_repository") or f"{display.rstrip('/')}/settings/repository/"


def _match_row(
    api: ValohaiAPI, row: JSONObject, remote: NormalizedRemote | None, folded_name: str | None
) -> tuple[ProjectMatch | None, bool]:
    """Match one `repositories/` or `projects/` row; the flag marks an unprovable remote match."""
    if remote:
        try:
            candidate = normalize_remote(row["url"], stored=True)
        except _AmbiguousSCPRemote as exc:
            return None, _could_match_ambiguous_remote(exc, remote)
        except ToolError:
            return None, False
        if candidate.identity != remote.identity:
            return None, _git_suffix_ambiguous(candidate, remote) or _ssh_home_user_ambiguous(candidate, remote)
        project = row["project"]
    elif row["name"].casefold() == folded_name:
        project = row
    else:
        return None, False
    display, repository_settings = project_links(api, project)
    match = ProjectMatch(
        id=project["id"],
        name=project["name"],
        owner=project["owner"]["username"],
        web_url=display,
        repository_settings_url=repository_settings,
    )
    return match, False


async def find_matching_projects(
    api: ValohaiAPI,
    *,
    git_remote_url: str | None = None,
    name: str | None = None,
    stop_on_match: bool = False,
) -> list[ProjectMatch]:
    """Only creation may stop at the first match; lookup must distinguish one project from several."""
    if git_remote_url is None and name is None:
        raise ToolError("Pass a git_remote_url or a project name.")
    remote = normalize_remote(git_remote_url) if git_remote_url is not None else None
    path = "repositories/" if remote else "projects/"
    folded_name = name.casefold() if name is not None else None
    matches: dict[str, ProjectMatch] = {}
    possible_match = False
    scanned = 0
    for _ in range(MAX_SCAN_PAGES):
        page = await api.get(path, {"limit": SCAN_PAGE_SIZE, "no_count": 1, "offset": scanned})
        rows = page["results"]
        for row in rows:
            match, possible = _match_row(api, row, remote, folded_name)
            possible_match = possible_match or possible
            if match is None:
                continue
            matches[match["id"]] = match
            if stop_on_match:
                return [match]
        scanned += len(rows)
        if page["next"] is None:
            if possible_match and not matches:
                raise ToolError(
                    "PROJECT_SEARCH_INCOMPLETE: A stored SSH path or .git alias could refer to this repository. "
                    "Verify the existing project with get_context using its "
                    "owner/name, project ID or project UI URL before creating a project."
                )
            return list(matches.values())
        if not rows:
            break
    known = ", ".join(f"{m['owner']}/{m['name']} ({m['id']})" for m in list(matches.values())[:MAX_REPORTED_CANDIDATES])
    raise ToolError(
        f"PROJECT_SEARCH_INCOMPLETE: stopped after {scanned} entries."
        + (f" Known matches (up to {MAX_REPORTED_CANDIDATES}): {known}." if known else "")
        + " Verify with get_context using an owner/name, project ID or UI URL; do not create a project."
    )


def register(mcp: FastMCP, *, settings: Settings) -> None:
    @mcp.tool
    async def find_project(git_remote_url: str | None = None, name: str | None = None) -> list[ProjectMatch]:
        """Find accessible Valohai projects by SSH/HTTPS remote, or by exact name if no remote is given.
        For a checkout, read origin with local Git tools. Without them, ask for the credential-free URL (and
        any known pushed HEAD for setup). Lookup needs only the URL. Use the existing match; ask if ambiguous.
        Only PROJECT_NOT_FOUND for a remote leads to setup. An incomplete search never permits creation.
        """
        matches = await find_matching_projects(get_request_api(settings), git_remote_url=git_remote_url, name=name)
        if not matches:
            if git_remote_url is None:
                raise ToolError("PROJECT_NOT_FOUND: no accessible project matches that name. Check the repository URL.")
            raise ToolError("PROJECT_NOT_FOUND: no accessible project matches the remote.")
        return matches
