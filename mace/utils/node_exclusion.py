#!/usr/bin/env python3
"""
Node Exclusion Utility for MACE SLURM Scripts

This module provides functionality to query available SLURM nodes and generate
compact exclusion strings for SLURM submission scripts.

Author: Marcus Djokic
"""

import os
import subprocess
import re
from typing import Callable, Dict, List, Tuple, Optional, Sequence, Set
import sys


# Every choice an exclusion menu offers, by a stable key, with the one label
# every menu shows for it. "{mendoza}" is filled from the group's node list
# (group_nodes: [slurm] exclude_group, else MENDOZA_NODES on MSU HPCC).
EXCLUSION_CHOICES = {
    'none': "No exclusions (use all available nodes)",
    'amd20': "Exclude AMD20 only (amr + nvf): memory issues with CRYSTAL23",
    'all_amd': "Exclude ALL AMD nodes (amd24 + amd22 + amd21 + amd20)",
    'all_intel': "Exclude ALL Intel nodes (intel21 + intel18)",
    'mendoza': "Exclude Mendoza group nodes ({mendoza}) (save CPU hours)",
    'custom': "Custom selection (choose specific types or clusters)",
    'by_type': "Exclude all nodes of a specific type (amr, nvf, agg, etc.)",
    'manual': "Custom node exclusion list",
}

# Which choices each menu offers, in order: position + 1 is the option number.
# Users and piped scripts answer by number, so never reorder these.
MANAGER_MENU = ('none', 'amd20', 'all_amd', 'all_intel', 'mendoza', 'custom')
PLANNER_MENU = ('none', 'amd20', 'mendoza', 'by_type', 'manual')
# These menus name MSU HPCC's node types and the Mendoza group's nodes. On
# any other SLURM cluster both menus are this one (site_menu).
GENERIC_MENU = ('none', 'by_type', 'manual')

# The choice an empty answer selects, in every menu (when it offers it;
# else 'none'). No exclusion by default (1.1.7, Marcus: "not for everyone
# or the default in the codebase"); site.toml [crystal] node_features keeps
# CRYSTAL jobs to chosen node types for those who want it.
DEFAULT_EXCLUSION_CHOICE = 'none'


def _site():
    try:
        from mace.submission import site
        return site
    except ImportError:          # pragma: no cover - run without the mace package
        return None


def msu_menus(env=None) -> bool:
    """MSU HPCC's choices apply here: on MSU HPCC, or where there is no
    SLURM to ask (a workstation keeps today's menus)."""
    site = _site()
    return True if site is None else site.msu_choices(env)


# The named groups `mace submit` excludes with one switch each: kind -> (switch, label). The GUI's Submit dialog
# offers them where msu_menus() says the cluster's choices apply; the CLI accepts the switches everywhere.
SUBMIT_GROUPS = {
    "amd20": ("--exclude-amd20", "the AMD20 nodes (amr and nvf types)"),
    "mendoza": ("--exclude-mendoza", "the Mendoza group's nodes"),
}


def submit_groups(env=None) -> List[Dict[str, str]]:
    """The named exclusions to offer on this cluster ([] where MSU HPCC's choices do not apply; the group
    choice only while its node list is not empty)."""
    if not msu_menus(env):
        return []
    offered = group_offered(env)
    return [{"kind": k, "switch": sw, "label": label} for k, (sw, label) in SUBMIT_GROUPS.items()
            if not (k == "mendoza" and not offered)]


def group_nodes(env=None) -> List[str]:
    """The nodes the group-nodes exclusion choice avoids: [slurm] exclude_group when a settings file (or a
    plan's site) sets it ([] = no such choice), else the built-in list (NodeExclusionManager.MENDOZA_NODES) where
    MSU HPCC's choices apply, else none."""
    site = _site()
    if site is not None:
        try:
            nodes = site.load(env).exclude_group
        except site.SiteConfigError:     # an invalid site.toml: its error is shown where the settings are read
            nodes = None
        if nodes is not None:
            return list(nodes)
    return list(NodeExclusionManager.MENDOZA_NODES) if msu_menus(env) else []


def group_partition(env=None) -> Optional[str]:
    """The partition the group's node list is checked against: [slurm] exclude_group_partition, else the account
    a job resolves to here (a buy-in account's partition carries its name), else None (no check)."""
    site = _site()
    if site is None:
        return None
    try:
        part = site.load(env).exclude_group_partition
    except site.SiteConfigError:
        part = ""
    if part:
        return part
    return site.account(env)                # None when the settings are invalid: no check


def group_partitions(nodes: Sequence[str], env=None) -> Optional[Set[str]]:
    """The partitions holding any of ``nodes``: one ``sinfo -h -N -n <nodes> -o "%N %P"`` (one node and partition
    per line; the default partition carries a trailing '*'), 10 s timeout, cached a day; None when SLURM does not
    answer here."""
    site = _site()
    if site is None or not nodes:
        return None
    import json as _json
    import shutil
    e = dict(os.environ if env is None else env)
    exe = shutil.which("sinfo", path=e.get("PATH"))
    if not exe:
        return None
    key = _json.dumps(["SLURM-group-partitions", exe, sorted(nodes)])
    if key in site._SLURM_MEMO:
        return site._SLURM_MEMO[key]
    hit = site._slurm_cached(key, e)
    if hit and isinstance(hit.get("partitions"), list):
        site._SLURM_MEMO[key] = set(hit["partitions"])
        return site._SLURM_MEMO[key]
    r = site._slurm_run([exe, "-h", "-N", "-n", ",".join(nodes), "-o", "%N %P"], e)
    if r is None or r.returncode != 0:
        site._SLURM_MEMO[key] = None
        return None
    parts = {f[1].rstrip("*") for f in (l.split() for l in r.stdout.splitlines()) if len(f) >= 2}
    site.envmodules.cache_put(key, {"partitions": sorted(parts), "name": "SLURM"}, e)
    site._SLURM_MEMO[key] = parts
    return parts


def group_offered(env=None) -> bool:
    """The group-nodes choice is offered (brief PX-ACCT section 10, round 167 "2a"): its node list is not empty, and
    the user set the list ([slurm] exclude_group in a settings file), or one of the user's SLURM accounts names a
    partition that holds a listed node (at MSU HPCC a buy-in partition carries its account's name), or SLURM
    cannot be asked here (no SLURM, accounting unreadable, detection off: the menus a workstation had). Names no
    account."""
    nodes = group_nodes(env)
    if not nodes:
        return False
    site = _site()
    if site is None:
        return True
    e = dict(os.environ if env is None else env)
    conf = site.safe_load(e)
    if conf.sources.get("exclude_group", "built-in") != "built-in":
        return True
    if not site.account_detection_applies(conf, e):
        return True
    assoc = site.slurm_associations(e)
    parts = group_partitions(nodes, e) if assoc is not None else None
    if assoc is None or parts is None:
        return True
    return bool(set(assoc["accounts"]) & parts)


def site_menu(menu: Sequence[str], env=None) -> Tuple[Optional[str], ...]:
    """``menu`` as offered on this cluster. Off MSU HPCC: GENERIC_MENU. On
    it, the group-nodes choice only where group_offered says so (its list not empty; the user's own list, a
    partition of one of the user's accounts holding a listed node, or no SLURM to ask); a hidden choice keeps its
    number (None), so the other answers do not move."""
    if not msu_menus(env):
        return GENERIC_MENU
    if not group_offered(env):
        return tuple(None if k == 'mendoza' else k for k in menu)
    return tuple(menu)

# Notes shown next to a cluster generation wherever the clusters are listed.
CLUSTER_NOTES = {
    'amd24': 'newest',
    'amd20': 'memory issues with CRYSTAL23',
    'amd20-v100': 'memory issues with CRYSTAL23',
}


def menu_default_answer(menu: Sequence[str]) -> str:
    """The option number that selects DEFAULT_EXCLUSION_CHOICE in ``menu``
    ('none' in a menu without it)."""
    key = DEFAULT_EXCLUSION_CHOICE if DEFAULT_EXCLUSION_CHOICE in menu else 'none'
    return str(list(menu).index(key) + 1)


def menu_choice(menu: Sequence[str], answer: str) -> Optional[str]:
    """The choice key an answer selects in ``menu``; None if it selects nothing.

    An empty answer selects the default choice."""
    answer = answer.strip() or menu_default_answer(menu)
    numbered = {str(i): key for i, key in enumerate(menu, 1) if key}
    return numbered.get(answer)


class NodeExclusionManager:
    """Manages SLURM node exclusion for job submissions."""

    # Common node types in the HPC cluster
    KNOWN_NODE_TYPES = ['amr', 'nvf', 'nvl', 'agg', 'agx', 'skl', 'nfh', 'neh', 'nel', 'acm', 'nal', 'nif', 'dev']

    # Node type descriptions with cluster generation
    NODE_TYPE_INFO = {
        'amr': 'AMD EPYC 7452 (amd20)',
        'nvf': 'AMD EPYC 7452 + V100 (amd20-v100)',
        'agg': 'Intel Aggregator (amd24)',
        'agx': 'Intel AGX (amd24)',
        'nfh': 'NVIDIA H-series (amd24)',
        'neh': 'Enhanced H-series (amd24)',
        'nel': 'Enhanced L-series (amd24)',
        'acm': 'ACM compute (amd22)',
        'nal': 'NAL nodes (amd21)',
        'nif': 'NIF nodes (intel21)',
        'skl': 'Intel Skylake (intel18)',
        'nvl': 'NVIDIA L-series (intel18-v100)',
        'dev': 'Development/test nodes'
    }

    # Cluster generation groupings
    CLUSTER_TYPES = {
        'amd24': ['agg', 'agx', 'nfh', 'neh', 'nel'],
        'amd22': ['acm'],
        'amd21': ['nal'],
        'amd20': ['amr'],
        'amd20-v100': ['nvf'],
        'intel21': ['nif'],
        'intel18': ['skl'],
        'intel18-v100': ['nvl']
    }

    # Predefined exclusion sets
    MENDOZA_NODES = ['agg-011', 'agg-012', 'amr-163', 'amr-178', 'amr-179']

    # AMD20 node types (amr + nvf) - kept for backward compatibility
    AMD20_NODE_TYPES = ['amr', 'nvf']

    def __init__(self):
        """Initialize the node exclusion manager."""
        self.available_nodes = {}
        self._msu = None

    @property
    def msu(self) -> bool:
        """MSU HPCC's node types and examples apply here (msu_menus)."""
        if self._msu is None:
            self._msu = msu_menus()
        return self._msu

    def node_types(self) -> List[str]:
        """The node types (name prefixes) offered for "exclude by type":
        MSU HPCC's, else the ``<type>-<number>`` prefixes SLURM lists here."""
        if self.msu:
            return list(self.KNOWN_NODE_TYPES)
        try:
            result = subprocess.run(["scontrol", "show", "nodes"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return []
        if result.returncode != 0:
            return []
        found = sorted(set(re.findall(r'NodeName=([a-z]+)-\d+', result.stdout or '')))
        return found

    def node_examples(self) -> Tuple[str, str]:
        """(single nodes, ranges): the examples the node-list prompts show."""
        if self.msu:
            return "amr-042,amr-050,nvf-123", "amr-[042-050],nvf-[100-110]"
        return "node-042,node-050", "node-[042-050]"

    def get_amd20_nodes(self) -> List[str]:
        """
        Query and return all AMD20 nodes (amr + nvf types).

        Returns:
            Combined list of all amr and nvf nodes
        """
        all_amd20_nodes = []
        for node_type in self.AMD20_NODE_TYPES:
            nodes = self.query_nodes_by_type(node_type)
            all_amd20_nodes.extend(nodes)
        return sorted(all_amd20_nodes, key=self._extract_node_number)

    def get_nodes_by_cluster(self, cluster_type: str) -> List[str]:
        """
        Query and return all nodes for a specific cluster generation.

        Args:
            cluster_type: Cluster generation (e.g., 'amd24', 'amd22', 'intel18')

        Returns:
            Combined list of all nodes in that cluster generation
        """
        if cluster_type not in self.CLUSTER_TYPES:
            print(f"Warning: Unknown cluster type '{cluster_type}'")
            return []

        all_nodes = []
        node_types = self.CLUSTER_TYPES[cluster_type]

        for node_type in node_types:
            nodes = self.query_nodes_by_type(node_type)
            all_nodes.extend(nodes)

        return sorted(all_nodes, key=self._extract_node_number)

    def get_all_amd_nodes(self) -> List[str]:
        """Query and return all AMD cluster nodes."""
        all_nodes = []
        amd_clusters = ['amd24', 'amd22', 'amd21', 'amd20', 'amd20-v100']

        for cluster in amd_clusters:
            nodes = self.get_nodes_by_cluster(cluster)
            all_nodes.extend(nodes)

        return sorted(all_nodes, key=self._extract_node_number)

    def get_all_intel_nodes(self) -> List[str]:
        """Query and return all Intel cluster nodes."""
        all_nodes = []
        intel_clusters = ['intel21', 'intel18', 'intel18-v100']

        for cluster in intel_clusters:
            nodes = self.get_nodes_by_cluster(cluster)
            all_nodes.extend(nodes)

        return sorted(all_nodes, key=self._extract_node_number)

    def query_nodes_by_type(self, node_type: str) -> List[str]:
        """
        Query SLURM for all available nodes of a specific type.

        Args:
            node_type: Node prefix (e.g., 'amr', 'nvf', 'agg')

        Returns:
            List of node names matching the type
        """
        try:
            # Query SLURM for nodes. No shell / no piped grep: node_type is
            # user-controlled (CLI --query/--exclude-type, interactive planner),
            # so shell=True here was a command-injection vector. The grep was
            # redundant anyway — the regex loop below already filters by type.
            result = subprocess.run(
                ["scontrol", "show", "nodes"],
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode != 0:
                print(f"Warning: Could not query nodes of type '{node_type}'")
                return []

            # Parse node names (re.escape: node_type may contain regex metachars)
            nodes = []
            pattern = rf'NodeName=({re.escape(node_type)}-\d+)'
            for line in result.stdout.split('\n'):
                match = re.search(pattern, line)
                if match:
                    nodes.append(match.group(1))

            return sorted(nodes, key=self._extract_node_number)

        except subprocess.TimeoutExpired:
            print(f"Error: Timeout querying nodes of type '{node_type}'")
            return []
        except Exception as e:
            print(f"Error querying nodes: {e}")
            return []

    def query_partition_nodes(self, partition: Optional[str] = None) -> List[str]:
        """Every node SLURM currently lists in a partition (None: group_partition(),
        the one the group's node list is checked against; [] when there is none).

        The buy-in partition is not static - nodes get added, retired or
        renamed - so the exclusion list has to be checkable against it rather
        than trusted. Uses sinfo because scontrol has no partition filter;
        -h drops the header and -N lists one node per line, so the output needs
        no range expansion.

        Returns an empty list when SLURM is not reachable (a laptop), which the
        caller must treat as "unknown", never as "the partition is empty".

        The timeout is short because this runs inside the exclusion menu, where
        an unresponsive slurmctld must cost the user a pause and not a stall; a
        partition listing that has not answered in ten seconds is not coming.
        """
        if partition is None:
            partition = group_partition()
        if not partition:
            return []
        try:
            result = subprocess.run(
                ["sinfo", "-h", "-p", partition, "-N", "-o", "%N"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode != 0:
                return []
            return sorted({ln.strip() for ln in result.stdout.split("\n") if ln.strip()})
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return []

    def check_exclusion_drift(self, partition: Optional[str] = None,
                              exclude: Optional[List[str]] = None) -> dict:
        """Compare the group's node list against what the partition holds now
        (partition None: group_partition(); exclude None: group_nodes()).

        Answers the question the hardcoded list cannot: are these nodes still
        there? A stale entry is harmless to SLURM but hides the fact that the
        node it was protecting against is gone, and a node that has been
        renamed silently stops being excluded at all.

        Returns {'available': bool, 'partition': [...], 'excluded': [...],
                 'still_present': [...], 'stale': [...]}. 'available' is False
        when SLURM could not be reached, and the other lists are then empty -
        callers must not read "no drift" from that.
        """
        excluded = sorted(exclude if exclude is not None else group_nodes())
        present = self.query_partition_nodes(partition)
        if not present:
            return {"available": False, "partition": [], "excluded": excluded,
                    "still_present": [], "stale": []}
        present_set = set(present)
        return {
            "available": True,
            "partition": present,
            "excluded": excluded,
            "still_present": [n for n in excluded if n in present_set],
            "stale": [n for n in excluded if n not in present_set],
        }

    def stale_exclusion_notice(self, exclude: Optional[List[str]] = None,
                               partition: Optional[str] = None) -> Optional[str]:
        """One line to show a user who has just chosen the hardcoded exclusion.

        That menu choice is the only moment anyone looks at this list, and it
        only happens on the cluster, which is the only place the check means
        anything - so the drift check belongs here and nowhere near an
        unattended submission.

        Returns None whenever there is nothing certain to say: off-cluster, no
        SLURM, or no drift. Anything the check raises is swallowed for the same
        reason - a failed check must never turn into a warning about the nodes,
        which would be a lie, nor into an interruption.
        """
        try:
            if partition is None:
                partition = group_partition()
            if not partition:
                return None
            drift = self.check_exclusion_drift(partition, exclude)
        except Exception:
            return None

        if not drift["available"] or not drift["stale"]:
            return None

        return (f"Note: {', '.join(drift['stale'])} no longer in {partition}. "
                f"The remaining nodes are still excluded, but a node that was "
                f"renamed rather than retired is no longer being avoided - "
                f"check [slurm] exclude_group (mace site shows it; "
                f"mace site set slurm.exclude_group changes it).")

    def _extract_node_number(self, node_name: str) -> int:
        """
        Extract the numeric part from a node name.

        Args:
            node_name: Node name like 'amr-042' or 'nvf-123'

        Returns:
            The numeric part as an integer
        """
        match = re.search(r'-(\d+)$', node_name)
        if match:
            return int(match.group(1))
        return 0

    def _parse_node_list(self, nodes: List[str]) -> Tuple[str, List[int]]:
        """
        Parse a list of node names to extract prefix and numbers.

        Args:
            nodes: List of node names like ['amr-000', 'amr-001', ...]

        Returns:
            Tuple of (prefix, sorted list of numbers)
        """
        if not nodes:
            return ('', [])

        # Extract prefix from first node
        match = re.match(r'^([a-z]+)-', nodes[0])
        prefix = match.group(1) if match else ''

        # Extract all numbers
        numbers = []
        for node in nodes:
            num = self._extract_node_number(node)
            numbers.append(num)

        return (prefix, sorted(set(numbers)))

    def _group_into_ranges(self, numbers: List[int]) -> List[Tuple[int, int]]:
        """
        Group consecutive numbers into ranges.

        Args:
            numbers: Sorted list of integers

        Returns:
            List of (start, end) tuples representing ranges
        """
        if not numbers:
            return []

        ranges = []
        start = numbers[0]
        end = numbers[0]

        for i in range(1, len(numbers)):
            if numbers[i] == end + 1:
                # Consecutive number, extend range
                end = numbers[i]
            else:
                # Gap found, save current range and start new one
                ranges.append((start, end))
                start = numbers[i]
                end = numbers[i]

        # Add final range
        ranges.append((start, end))

        return ranges

    def _format_range(self, start: int, end: int, width: int = 3) -> str:
        """
        Format a range of numbers with proper zero-padding.

        Args:
            start: Start of range
            end: End of range
            width: Number of digits for zero-padding (default: 3)

        Returns:
            Formatted range string (e.g., '000-042' or '042' if single)
        """
        if start == end:
            return f"{start:0{width}d}"
        else:
            return f"{start:0{width}d}-{end:0{width}d}"

    def create_exclude_string(self, nodes: List[str]) -> str:
        """
        Create a compact SLURM exclude string from a list of nodes.

        Args:
            nodes: List of node names to exclude

        Returns:
            Formatted exclude string (e.g., 'amr-[000-042,050-100]')
            For mixed prefixes: 'agg-[011-012],amr-[163,178-179]'
        """
        if not nodes:
            return ""

        # Group nodes by prefix
        prefix_groups = {}
        for node in nodes:
            match = re.match(r'^([a-z]+)-(\d+)$', node)
            if match:
                prefix = match.group(1)
                if prefix not in prefix_groups:
                    prefix_groups[prefix] = []
                prefix_groups[prefix].append(node)

        # If only one prefix, use simple format
        if len(prefix_groups) == 1:
            prefix, nodes_list = list(prefix_groups.items())[0]
            _, numbers = self._parse_node_list(nodes_list)
            if not numbers:
                return ""

            ranges = self._group_into_ranges(numbers)

            # Format ranges into compact notation
            range_strs = [self._format_range(start, end) for start, end in ranges]

            if len(range_strs) == 1 and '-' not in range_strs[0]:
                # Single node, no brackets needed
                return f"{prefix}-{range_strs[0]}"
            else:
                # Multiple ranges or single range, use bracket notation
                return f"{prefix}-[{','.join(range_strs)}]"
        else:
            # Multiple prefixes, use multi-type format
            return self.create_multi_type_exclude_string(prefix_groups)

    def create_multi_type_exclude_string(self, exclude_dict: dict) -> str:
        """
        Create exclude string for multiple node types.

        Args:
            exclude_dict: Dictionary mapping node types to lists of nodes
                         e.g., {'amr': ['amr-000', 'amr-001'], 'agg': ['agg-011']}

        Returns:
            Combined exclude string (e.g., 'amr-[000-001],agg-011')
        """
        exclude_parts = []

        for node_type, nodes in exclude_dict.items():
            if nodes:
                exclude_str = self.create_exclude_string(nodes)
                if exclude_str:
                    exclude_parts.append(exclude_str)

        return ','.join(exclude_parts)

    def mendoza_exclude_string(self) -> str:
        """The --exclude value for the group's nodes (group_nodes: [slurm] exclude_group, else the built-in list)."""
        return self.create_exclude_string(group_nodes())

    def menu_lines(self, menu: Sequence[str]) -> List[str]:
        """The numbered option lines of ``menu``, e.g. '1) No exclusions ...'
        (a hidden choice, None, keeps its number but has no line)."""
        mendoza = self.mendoza_exclude_string().replace('],', '], ')
        return [f"{i}) {EXCLUSION_CHOICES[key].format(mendoza=mendoza)}"
                for i, key in enumerate(menu, 1) if key]

    def name_rule(self) -> str:
        """The node names exclude_string_from_node_list recognizes, in words (a warning's)."""
        if self.msu:
            return "<letters>-<digits>, for example node-042, or the bracket form node-[042-050]"
        return "letters, digits, '.', '_' and '-', at most 63 characters, or the bracket form node-[042-050]"

    #: what no --exclude-nodes name may hold: a space, a quote or ';' (Marcus, round 209 item 13) and a control
    #: character (a newline ends the job script's #SBATCH line); every other name is passed on (question 24 "b")
    REFUSED_NAME = re.compile(r"[\s'\";\x00-\x1f\x7f]")

    @staticmethod
    def split_names(custom_input: str) -> List[str]:
        """The names of a typed node list: split at the commas outside SLURM's brackets (css-[001,003] is one)."""
        names, depth, cur = [], 0, ""
        for ch in custom_input:
            depth = depth + 1 if ch == "[" else max(0, depth - 1) if ch == "]" else depth
            if ch == "," and depth == 0:
                names.append(cur.strip())
                cur = ""
            else:
                cur += ch
        return names + [cur.strip()]

    def refused_names(self, custom_input: str) -> List[str]:
        """The names of ``custom_input`` mace submit --exclude-nodes refuses (``REFUSED_NAME``)."""
        return [n for n in self.split_names(custom_input) if self.REFUSED_NAME.search(n)]

    def exclude_string_from_node_list(self, custom_input: str,
                                      warn: Callable[[str], None] = print,
                                      unknown: Optional[List[str]] = None) -> str:
        """Turn a typed node list into an --exclude value.

        A value already in SLURM bracket form is used as given; otherwise it
        is read as comma-separated node names, and ``warn`` is told about each
        name that is not of the form 'abc-123' before it is skipped. With
        ``unknown`` (a list), such a name is passed on as typed instead and
        added to it, so the caller names it in one warning (mace submit
        --exclude-nodes, F456-47 N5; Marcus, question 24 "b"), and the
        bracket form is taken per name (``split_names``): a name in it is
        kept as typed, the others are checked (RF456-R2-3).
        """
        if unknown is None and '[' in custom_input and ']' in custom_input:
            return custom_input

        node_groups = {}
        others = []
        for node in self.split_names(custom_input):
            match = re.match(r'^([a-z]+)-(\d+)$', node)
            if match:
                node_groups.setdefault(match.group(1), []).append(node)
            elif '[' in node and ']' in node:
                others.append(node)          # SLURM's bracket form, as typed
            elif not self.msu and re.match(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$', node):
                others.append(node)          # another cluster's node names, as typed
            elif unknown is not None:
                if node:
                    others.append(node)      # passed on as typed; the caller warns
                    unknown.append(node)
            else:
                warn(f"Warning: Invalid node format '{node}', skipping")

        return ','.join(p for p in [self.create_multi_type_exclude_string(node_groups)] + others if p)

    def interactive_node_exclusion(self) -> Optional[str]:
        """
        Interactive prompt for node exclusion configuration.

        Returns:
            SLURM exclude string or None if no exclusion requested
        """
        print("\n" + "="*70)
        print("SLURM Node Exclusion Configuration")
        print("="*70)

        menu = site_menu(MANAGER_MENU)
        # Show cluster information first (MSU HPCC's cluster generations)
        if menu != GENERIC_MENU:
            print("\n📊 Cluster Overview:")
        for family in (('AMD', 'Intel') if menu != GENERIC_MENU else ()):
            if family == 'Intel':
                print("")
            print(f"  {family} Clusters:")
            for cluster, types in self.CLUSTER_TYPES.items():
                if cluster.startswith(family.lower()):
                    note = CLUSTER_NOTES.get(cluster)
                    note = f" ({note})" if note else ""
                    print(f"    • {cluster}: {', '.join(types)}{note}")

        print("\n" + "="*70)
        print("Select exclusion option:")
        print("="*70)
        for line in self.menu_lines(menu):
            print(line)

        choice = menu_choice(menu, input(
            f"\nEnter choice [1-{len(menu)}] "
            f"(default: {menu_default_answer(menu)}): "))

        if choice == "none":
            print("\nNo node exclusions will be applied.")
            return None

        elif choice == "amd20":
            return self._exclude_amd20_nodes()

        elif choice == "all_amd":
            return self._exclude_all_amd_nodes()

        elif choice == "all_intel":
            return self._exclude_all_intel_nodes()

        elif choice == "mendoza":
            exclude_str = self.mendoza_exclude_string()
            print(f"\nExcluding Mendoza nodes: {exclude_str}")
            notice = self.stale_exclusion_notice()
            if notice:
                print(notice)
            return exclude_str

        elif choice == "custom":
            return self._custom_selection()

        elif choice == "by_type":
            return self._exclude_by_type()

        elif choice == "manual":
            return self._custom_exclusion()

        else:
            print("Invalid choice. No exclusions will be applied.")
            return None

    def _exclude_amd20_nodes(self) -> Optional[str]:
        """Handle exclusion of all AMD20 nodes (amr + nvf)"""
        print("\nQuerying SLURM for all AMD20 nodes (amr + nvf)...")
        amd20_nodes = self.get_amd20_nodes()

        if not amd20_nodes:
            print("No AMD20 nodes found")
            return None

        # Count by type
        amr_count = sum(1 for n in amd20_nodes if n.startswith('amr-'))
        nvf_count = sum(1 for n in amd20_nodes if n.startswith('nvf-'))

        print(f"Found {len(amd20_nodes)} AMD20 nodes:")
        print(f"  - amr (AMD EPYC 7452): {amr_count} nodes")
        print(f"  - nvf (AMD EPYC 7452 + V100): {nvf_count} nodes")

        confirm = input(f"\nExclude all {len(amd20_nodes)} AMD20 nodes? [Y/n]: ").strip().lower()
        if confirm in ['', 'y', 'yes']:
            exclude_str = self.create_exclude_string(amd20_nodes)
            print(f"\nExclude string: {exclude_str}")
            return exclude_str
        else:
            print("Exclusion canceled.")
            return None

    def _exclude_all_amd_nodes(self) -> Optional[str]:
        """Handle exclusion of all AMD nodes."""
        print("\nQuerying SLURM for ALL AMD nodes...")
        amd_nodes = self.get_all_amd_nodes()

        if not amd_nodes:
            print("No AMD nodes found")
            return None

        # Count by cluster
        print(f"Found {len(amd_nodes)} AMD nodes across all generations:")
        for cluster in ['amd24', 'amd22', 'amd21', 'amd20', 'amd20-v100']:
            cluster_nodes = self.get_nodes_by_cluster(cluster)
            if cluster_nodes:
                node_types = ', '.join(self.CLUSTER_TYPES[cluster])
                print(f"  - {cluster}: {len(cluster_nodes)} nodes ({node_types})")

        confirm = input(f"\nExclude all {len(amd_nodes)} AMD nodes? [Y/n]: ").strip().lower()
        if confirm in ['', 'y', 'yes']:
            exclude_str = self.create_exclude_string(amd_nodes)
            print(f"\nExclude string: {exclude_str}")
            return exclude_str
        else:
            print("Exclusion canceled.")
            return None

    def _exclude_all_intel_nodes(self) -> Optional[str]:
        """Handle exclusion of all Intel nodes."""
        print("\nQuerying SLURM for ALL Intel nodes...")
        intel_nodes = self.get_all_intel_nodes()

        if not intel_nodes:
            print("No Intel nodes found")
            return None

        # Count by cluster
        print(f"Found {len(intel_nodes)} Intel nodes across all generations:")
        for cluster in ['intel21', 'intel18', 'intel18-v100']:
            cluster_nodes = self.get_nodes_by_cluster(cluster)
            if cluster_nodes:
                node_types = ', '.join(self.CLUSTER_TYPES[cluster])
                print(f"  - {cluster}: {len(cluster_nodes)} nodes ({node_types})")

        confirm = input(f"\nExclude all {len(intel_nodes)} Intel nodes? [Y/n]: ").strip().lower()
        if confirm in ['', 'y', 'yes']:
            exclude_str = self.create_exclude_string(intel_nodes)
            print(f"\nExclude string: {exclude_str}")
            return exclude_str
        else:
            print("Exclusion canceled.")
            return None

    def _custom_selection(self) -> Optional[str]:
        """Handle custom selection - either by cluster or by node type."""
        print("\n" + "="*70)
        print("Custom Selection")
        print("="*70)
        print("\n1) Select by cluster generation (amd24, amd22, intel18, etc.)")
        print("2) Select by node type (amr, nvf, agg, skl, etc.)")
        print("3) Manual node list (e.g., amr-042,nvf-100)")

        sub_choice = input("\nSelect method [1-3]: ").strip()

        if sub_choice == "1":
            return self._exclude_by_cluster()
        elif sub_choice == "2":
            return self._exclude_by_type()
        elif sub_choice == "3":
            return self._custom_exclusion()
        else:
            print("Invalid choice.")
            return None

    def _exclude_by_cluster(self) -> Optional[str]:
        """Handle exclusion by cluster generation."""
        # Numbered in CLUSTER_TYPES order; the last number picks several.
        cluster_map = {str(i): cluster
                       for i, cluster in enumerate(self.CLUSTER_TYPES, 1)}
        multiple = str(len(cluster_map) + 1)

        print("\nAvailable cluster generations:")
        for number, cluster in cluster_map.items():
            note = CLUSTER_NOTES.get(cluster)
            note = f" ({note})" if note else ""
            types = ', '.join(self.CLUSTER_TYPES[cluster])
            print(f"  {number}) {cluster:<10} - {types}{note}")
        print(f"  {multiple}) Multiple clusters (comma/space separated)")

        choice = input(f"\nSelect cluster generation [1-{multiple}]: ").strip()

        clusters = []
        if choice in cluster_map:
            clusters = [cluster_map[choice]]
        elif choice == multiple:
            cluster_input = input("\nEnter cluster types (comma or space separated): ").strip()
            if ',' in cluster_input:
                clusters = [c.strip() for c in cluster_input.split(',') if c.strip()]
            else:
                clusters = [c.strip() for c in cluster_input.split() if c.strip()]
        else:
            print("Invalid choice.")
            return None

        if not clusters:
            print("No clusters specified.")
            return None

        # Query nodes for each cluster
        all_nodes = []
        cluster_counts = {}

        print(f"\nQuerying SLURM for cluster(s): {', '.join(clusters)}...")

        for cluster in clusters:
            if cluster not in self.CLUSTER_TYPES:
                print(f"  Warning: Unknown cluster type '{cluster}', skipping")
                continue

            nodes = self.get_nodes_by_cluster(cluster)
            if nodes:
                all_nodes.extend(nodes)
                node_types = self.CLUSTER_TYPES[cluster]
                cluster_counts[cluster] = {
                    'total': len(nodes),
                    'types': ', '.join(node_types)
                }
                print(f"  Found {len(nodes):3d} {cluster} nodes ({', '.join(node_types)})")
            else:
                print(f"  Found   0 {cluster} nodes")

        if not all_nodes:
            print(f"\nNo nodes found for specified cluster(s)")
            return None

        # Summary
        print(f"\nTotal: {len(all_nodes)} nodes across {len(cluster_counts)} cluster(s)")
        for cluster, info in cluster_counts.items():
            print(f"  - {cluster}: {info['total']} nodes ({info['types']})")

        confirm = input(f"\nExclude all {len(all_nodes)} nodes? [Y/n]: ").strip().lower()
        if confirm in ['', 'y', 'yes']:
            exclude_str = self.create_exclude_string(all_nodes)
            print(f"\nExclude string: {exclude_str}")
            return exclude_str
        else:
            print("Exclusion canceled.")
            return None

    def _exclude_by_type(self) -> Optional[str]:
        """Handle exclusion of all nodes by type(s) - supports multiple types."""
        known = self.node_types()
        print("\nAvailable node types:")
        for i, node_type in enumerate(known, 1):
            info = self.NODE_TYPE_INFO.get(node_type, '') if self.msu else ''
            print(f"{i}) {node_type:6s} - {info}" if info or self.msu else f"{i}) {node_type}")
        print(f"{len(known) + 1}) Enter custom type(s)")

        choice = input(f"\nSelect node type [1-{len(known) + 1}]: ").strip()

        # Parse the choice
        node_types = []
        try:
            choice_num = int(choice)
            if 1 <= choice_num <= len(known):
                node_types = [known[choice_num - 1]]
            elif choice_num == len(known) + 1:
                # Allow custom types - comma or space separated
                custom_input = input("\nEnter node type(s) (comma or space separated): ").strip()
                # Parse both comma and space separated
                if ',' in custom_input:
                    node_types = [t.strip() for t in custom_input.split(',') if t.strip()]
                else:
                    node_types = [t.strip() for t in custom_input.split() if t.strip()]
            else:
                print("Invalid choice.")
                return None
        except ValueError:
            print("Invalid input.")
            return None

        if not node_types:
            print("No node types specified.")
            return None

        # Query SLURM for each node type
        all_nodes = []
        node_counts = {}

        print(f"\nQuerying SLURM for node types: {', '.join(node_types)}...")

        for node_type in node_types:
            nodes = self.query_nodes_by_type(node_type)
            if nodes:
                all_nodes.extend(nodes)
                node_counts[node_type] = len(nodes)
                print(f"  Found {len(nodes):3d} {node_type} nodes")
            else:
                print(f"  Found   0 {node_type} nodes")

        if not all_nodes:
            print(f"\nNo nodes found for specified type(s)")
            return None

        # Summary
        print(f"\nTotal: {len(all_nodes)} nodes across {len(node_counts)} type(s)")
        for node_type, count in node_counts.items():
            print(f"  - {node_type}: {count} nodes")

        confirm = input(f"\nExclude all {len(all_nodes)} nodes? [Y/n]: ").strip().lower()
        if confirm in ['', 'y', 'yes']:
            exclude_str = self.create_exclude_string(all_nodes)
            print(f"\nExclude string: {exclude_str}")
            return exclude_str
        else:
            print("Exclusion canceled.")
            return None

    def _custom_exclusion(self) -> Optional[str]:
        """Handle custom node exclusion list."""
        single, ranges = self.node_examples()
        print("\nEnter nodes to exclude (comma-separated).")
        print("Examples:")
        print(f"  - Single nodes: {single}")
        print(f"  - With ranges: {ranges}")

        custom_input = input("\nNodes to exclude: ").strip()

        if not custom_input:
            print("No exclusions specified.")
            return None

        # Check if already in SLURM format
        if '[' in custom_input and ']' in custom_input:
            print(f"\nUsing provided exclude string: {custom_input}")
            return custom_input

        exclude_str = self.exclude_string_from_node_list(custom_input)
        print(f"\nCompact exclude string: {exclude_str}")

        return exclude_str


def main():
    """Main function for testing node exclusion functionality."""
    manager = NodeExclusionManager()

    if len(sys.argv) > 1:
        # Command-line mode
        if sys.argv[1] == '--query':
            if len(sys.argv) < 3:
                print("Usage: node_exclusion.py --query <node_type>")
                sys.exit(1)
            node_type = sys.argv[2]
            nodes = manager.query_nodes_by_type(node_type)
            print(f"Found {len(nodes)} nodes of type '{node_type}':")
            for node in nodes:
                print(f"  {node}")

        elif sys.argv[1] == '--exclude-type':
            if len(sys.argv) < 3:
                print("Usage: node_exclusion.py --exclude-type <node_type>")
                sys.exit(1)
            node_type = sys.argv[2]
            nodes = manager.query_nodes_by_type(node_type)
            exclude_str = manager.create_exclude_string(nodes)
            print(exclude_str)

        elif sys.argv[1] == '--test':
            # Test with example nodes
            test_nodes = [
                'amr-000', 'amr-001', 'amr-002', 'amr-005', 'amr-006',
                'amr-010', 'amr-011', 'amr-012', 'amr-015',
                'amr-100', 'amr-101', 'amr-102'
            ]
            exclude_str = manager.create_exclude_string(test_nodes)
            print(f"Test nodes: {test_nodes}")
            print(f"Exclude string: {exclude_str}")

        else:
            print("Unknown command")
            print("Usage: node_exclusion.py [--query <type> | --exclude-type <type> | --test]")
    else:
        # Interactive mode
        exclude_str = manager.interactive_node_exclusion()
        if exclude_str:
            print(f"\n{'='*70}")
            print("SLURM exclude line to add to your submission script:")
            print(f"#SBATCH --exclude={exclude_str}")
            print('='*70)


if __name__ == '__main__':
    main()
