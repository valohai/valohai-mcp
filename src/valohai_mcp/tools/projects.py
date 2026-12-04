import asyncio
import re
from collections import Counter
from dataclasses import dataclass
from typing import NotRequired, TypedDict
from urllib.parse import quote, urlsplit

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from valohai_mcp.api import JSONObject, QueryParams, ValohaiAPI, ValohaiAPIError
from valohai_mcp.auth import get_request_api
from valohai_mcp.settings import Settings

RECENT_PROJECT_LIMIT = 10
SCAN_PAGE_SIZE = 100
MAX_SCAN_PAGES = 5
MAX_REPOSITORIES_PER_PROJECT = 50
MAX_COLLABORATOR_SUGGESTIONS = 10
MAX_REPORTED_CANDIDATES = 5
PROPOSAL_CONCURRENCY = 2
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


def _git_suffix_variant(left: str, right: str) -> bool:
    return left + ".git" == right or right + ".git" == left


def _git_suffix_ambiguous(candidate: NormalizedRemote, remote: NormalizedRemote) -> bool:
    if candidate.git_suffix_aliases or remote.git_suffix_aliases:
        return False
    return _git_suffix_variant(candidate.identity, remote.identity)


def _ssh_home_user_ambiguous(candidate: NormalizedRemote, remote: NormalizedRemote) -> bool:
    # Only the lookup identity retains the stored SSH user; parse it so @ in the path is not a username.
    if not (candidate.identity.startswith("ssh://") and remote.identity.startswith("ssh://")):
        return False
    left, right = urlsplit(candidate.identity), urlsplit(remote.identity)
    return (
        left.path.startswith("/~/")
        and (left.hostname, left.port) == (right.hostname, right.port)
        and (left.username is None) != (right.username is None)
        and (left.path == right.path or (not remote.git_suffix_aliases and _git_suffix_variant(left.path, right.path)))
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


def validated_branch(branch: str) -> str:
    # Valohai interprets commas and wildcards as ref patterns.
    if not re.fullmatch(r"[\w./+-]{1,200}", branch) or branch.startswith(("tag/", "-")):
        raise ToolError("Pass a single default branch name, e.g. main, not a ref pattern.")
    return branch


def validated_name(name: str) -> str:
    if not name.strip():
        raise ToolError("Choose a project name.")
    return name


def validated_commit(commit: str) -> str:
    # A branch or an abbreviated SHA can identify several revisions; only the verified full head is safe.
    if re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", commit) is None:
        raise ToolError(
            "Pass the full 40- or 64-character commit SHA from the pushed HEAD, not an abbreviated SHA or ref."
        )
    return commit.lower()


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


class CreationSettings(TypedDict):
    name: str | None
    owner: str | None
    git_remote_url: str | None
    default_environment: str | None
    default_store: str | None
    default_branch: NotRequired[str]
    default_commit: NotRequired[str]


class ProjectProposal(TypedDict):
    settings: CreationSettings
    sources: dict[str, str]
    sampled_projects: int
    owner_count: int
    suggested_users: list[str]
    suggested_teams: list[str]


async def _optional_get(
    api: ValohaiAPI, limit: asyncio.Semaphore, path: str, params: QueryParams | None = None
) -> JSONObject | None:
    try:
        async with limit:
            return await api.get(path, params)
    except ValohaiAPIError as error:
        if error.status_code in {403, 404}:
            return None
        raise


def _unique_mode[T](values: list[T]) -> tuple[T | None, int]:
    top = Counter(values).most_common(2)
    if not top or (len(top) == 2 and top[0][1] == top[1][1]):
        return None, 0
    return top[0]


async def _propose_owner(
    api: ValohaiAPI, projects: list[JSONObject], remote: NormalizedRemote, limit: asyncio.Semaphore
) -> tuple[str | None, str]:
    async with limit:
        options = await api.get("projects/ownership_options/", {"full": 1})
    repos = await asyncio.gather(
        *(
            _optional_get(api, limit, "repositories/", {"project": p["id"], "limit": MAX_REPOSITORIES_PER_PROJECT})
            for p in projects
        )
    )
    choices = options["choices"]
    eligible = {c["name"] for c in choices if c["type"] != "team"}
    eligible_owners = []
    namespace_owners = []
    for project, page in zip(projects, repos, strict=True):
        owner = project["owner"]["username"]
        if owner not in eligible:
            continue
        eligible_owners.append(owner)
        if page is not None and any(
            (repo := _stored_remote(row["url"])) and repo.namespace == remote.namespace for row in page["results"]
        ):
            namespace_owners.append(owner)
    candidates = namespace_owners or eligible_owners
    owner, count = _unique_mode(candidates)
    if owner:
        subset = f" with repositories under {remote.namespace}" if namespace_owners else " with an available owner"
        return owner, f"Owns {count} of {len(candidates)} sampled projects{subset}."
    organizations = [choice["organization_name"] for choice in choices if choice["type"] == "organization"]
    if not projects and len(organizations) == 1:
        return organizations[0], "No project history; use the available organization and inherit its defaults."
    if len(choices) == 1:
        # A sole team choice advertises the org/team name that create_project forwards unchanged as the owner.
        return choices[0]["name"], "Only available creation owner; inherit its defaults."
    if not eligible and choices:
        return (
            None,
            "No direct personal or organization owner is available. Ask which advertised team choice to use; "
            "inherit its defaults.",
        )
    return (
        None,
        "No unique eligible owner from recent projects. Ask which personal or organization owner to use; inherit its defaults.",
    )


def _setting(settings: list[JSONObject], key: str, total: int) -> tuple[str | None, str]:
    if not total:
        return None, "No project history; inherit the owner default."
    value, count = _unique_mode([s[key] for s in settings])
    # Null inherits the owner default; a custom store also needs a majority, not just a plurality.
    if value is None or (key == "default_store" and count * 2 <= total):
        return (
            None,
            f"Inherit the owner default: no clear custom setting among {len(settings)} readable settings from {total} recent projects.",
        )
    return value, f"Used by {count} of {len(settings)} readable settings from {total} recent projects."


async def _collaborators(
    api: ValohaiAPI, projects: list[JSONObject], owner: str | None, limit: asyncio.Semaphore
) -> tuple[list[str], list[str], str]:
    same_owner = [p for p in projects if p["owner"]["username"] == owner]
    responses = await asyncio.gather(
        *(_optional_get(api, limit, f"projects/{p['id']}/collaborators/") for p in same_owner)
    )
    visible = [r for r in responses if r is not None]

    def common(field: str, key: str) -> list[str]:
        counts = Counter(name for r in visible for name in {item[key] for item in r[field]})
        return [name for name, n in counts.most_common() if n * 2 > len(same_owner)][:MAX_COLLABORATOR_SUGGESTIONS]

    reason = f"Only users and teams present in a majority of {len(same_owner)} same-owner projects ({len(visible)} readable). Review and add manually."
    return [name for name in common("collaborators", "username") if name != owner], common("teams", "name"), reason


async def build_project_proposal(
    api: ValohaiAPI,
    *,
    git_remote_url: str | None = None,
    name: str | None = None,
    default_branch: str | None = None,
    default_commit: str | None = None,
) -> ProjectProposal:
    remote = normalize_remote(git_remote_url) if git_remote_url is not None else None
    proposed_name = validated_name(name) if name is not None else None
    if remote and name is None:
        proposed_name = remote.name
    settings = CreationSettings(
        name=proposed_name,
        owner=None,
        git_remote_url=git_remote_url.strip() if git_remote_url is not None else None,
        default_environment=None,
        default_store=None,
    )
    sources = {
        "name": "Provided by caller."
        if name is not None
        else ("Derived from the repository name." if proposed_name else "Supply a project name."),
        "git_remote_url": "Provided Git remote." if remote else "A pushed remote is required for creation.",
        "environment_variables": "Set names and values manually: the proposal does not request or copy project environment variables.",
    }
    if remote and remote.url.startswith("ssh://"):
        sources["git_remote_url"] = (
            "Provided SSH remote. Valohai needs its own repository access; linking may require manual setup after creation."
        )
    if default_branch is not None:
        settings["default_branch"] = validated_branch(default_branch)
        sources["default_branch"] = "Remote default branch reported by the caller."
    if default_commit is not None:
        settings["default_commit"] = validated_commit(default_commit)
        sources["default_commit"] = "Pushed HEAD commit reported by the caller."
    page = await api.get("projects/", {"ordering": "-ctime", "limit": RECENT_PROJECT_LIMIT, "no_count": 1})
    projects = page["results"][:RECENT_PROJECT_LIMIT]
    users, teams = [], []
    if remote:
        limit = asyncio.Semaphore(PROPOSAL_CONCURRENCY)
        (settings["owner"], sources["owner"]), *responses = await asyncio.gather(
            _propose_owner(api, projects, remote, limit),
            *(_optional_get(api, limit, f"project-settings/{p['id']}/") for p in projects),
        )
        readable = [r for r in responses if r is not None]
        for key in ("default_environment", "default_store"):
            settings[key], sources[key] = _setting(readable, key, len(projects))
        owner = settings["owner"]
        # A majority store seen only in other owners' projects is not evidence for this owner.
        if settings["default_store"] is not None and settings["default_store"] not in {
            r["default_store"]
            for p, r in zip(projects, responses, strict=True)
            if r is not None and p["owner"]["username"] == owner
        }:
            settings["default_store"] = None
            sources["default_store"] = (
                "Inherit the owner default: the majority store was not used by the proposed owner."
            )
        users, teams, sources["collaborators"] = await _collaborators(api, projects, owner, limit)
    else:
        owner, count = _unique_mode([p["owner"]["username"] for p in projects])
        settings["owner"] = owner
        sources["owner"] = (
            f"Most common owner ({count} of {len(projects)} recent projects)."
            if owner
            else "No unique most common owner."
        )
        sources["default_environment"] = sources["default_store"] = "No remote supplied; inherit the owner default."
    return ProjectProposal(
        settings=settings,
        sources=sources,
        sampled_projects=len(projects),
        owner_count=sum(p["owner"]["username"] == owner for p in projects),
        suggested_users=users,
        suggested_teams=teams,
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
            raise ToolError(
                "PROJECT_NOT_FOUND: no accessible project matches the remote. For setup, verify a pushed HEAD "
                "with local Git tools (git ls-remote --symref origin HEAD) unless already known. Stop if none. "
                "Then call suggest_project_settings with the remote, branch and available SHA."
            )
        return matches

    @mcp.tool
    async def suggest_project_settings(
        git_remote_url: str | None = None,
        name: str | None = None,
        default_branch: str | None = None,
        default_commit: str | None = None,
    ) -> ProjectProposal:
        """Propose editable Valohai project settings with reasons from the ten newest accessible projects.
        After PROJECT_NOT_FOUND, pass the pushed remote and its known default_branch. If the client also has
        the full HEAD SHA, pass default_commit to pin the handoff; omit an unknown SHA, don't delay the proposal.
        Prefer a known public HTTPS clone URL; otherwise keep origin. Don't ask the user to probe repo visibility.
        With checkout access, check for root valohai.yaml at the pushed revision if available locally. If missing,
        offer project-only setup, not a run. Warn about private access; don't generate or push files. Show settings, reasons
        and any blockers before asking for approval. Without a remote, reports owner counts only. No writes or secrets.
        """
        return await build_project_proposal(
            get_request_api(settings),
            git_remote_url=git_remote_url,
            name=name,
            default_branch=default_branch,
            default_commit=default_commit,
        )
