"""Execute a selected Budgeted Evidence Tree as routed peer capability calls.

Scope and honesty
-----------------
This module closes the "tree is only planned, never executed" gap for
*image-capability* tasks (color / shape / spatial).  The selected tree becomes
a routing topology: the root runs the CLEVR program, and every capability the
program needs is requested from the agent that owns it.  A request is forwarded
along tree edges (root -> child -> ... -> owner), and only then is that agent's
model output used.

What this is
    * real, end-to-end answers from real per-node checkpoint predictions;
    * tree-routed: a capability owned by a descendant is reached only through
      the selected parent-child edges; unreachable agents are never queried;
    * auditable: every route path and serving agent is recorded.

What this is not
    * not a decentralized protocol: the root still hosts the program interpreter
      and aggregates the returned labels (offline root orchestration);
    * not a new p calibration: expected reliability remains a model quantity and
      must not be reported as measured accuracy;
    * not a count/exist implementation by itself: those heads need a provider
      that actually implements ``predict_count`` / ``predict_exist``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..e5.program_executor import ExecutionError, ProgramExecutor, program_functions
from ..e5.protocols import ImageEvidence

# Capabilities that are answered from per-image labels.
IMAGE_CAPABILITIES = ("color", "shape", "spatial")
# Answer types / final functions that require a query-level head.
QUERY_CAPABILITIES = ("count", "exist")


class TreeRoutingError(RuntimeError):
    """The selected tree cannot serve a capability or cannot answer at root."""


@dataclass
class PeerNode:
    """One selected agent that owns a single capability.

    ``provider`` may be a :class:`PredictionTableProvider`, a
    :class:`~adtl.e5.checkpoint_provider.CheckpointPredictor`, or any object
    exposing the corresponding capability methods.
    """

    name: str
    capability: str
    provider: Any


@dataclass
class RouteEvent:
    capability: str
    kind: str  # "labels" | "count" | "exist"
    path: list[str]
    served_by: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "kind": self.kind,
            "path": list(self.path),
            "served_by": self.served_by,
        }


def _final_capability(program: Sequence[Mapping[str, Any]]) -> str | None:
    """Map the final program function to the capability of the answer owner."""
    if not program:
        return None
    final = str(program[-1].get("function"))
    from ..e5.protocols import FUNCTION_TO_CAPABILITY

    return FUNCTION_TO_CAPABILITY.get(final)


def _supports(node: PeerNode, capability: str) -> bool:
    if node.capability == capability:
        return True
    # An existence head can be served by a count/existence agent; count stays
    # separate so a count answer is never silently produced by an exist head.
    return capability == "exist" and node.capability == "count"


class RoutedTreeProvider:
    """``CapabilityProvider`` that routes requests through selected tree edges.

    The root is the only entry point.  ``_locate`` walks the tree recursively:
    an agent that does not own the requested capability forwards the request to
    its children.  This is deliberately *not* a global lookup, so an agent that
    is selected but disconnected, or that is only reachable through the wrong
    branch, cannot serve the request.
    """

    def __init__(
        self,
        root: str,
        nodes: Mapping[str, PeerNode],
        edges: Sequence[Sequence[str]],
    ):
        if root not in nodes:
            raise TreeRoutingError(f"root {root!r} is not a selected node")
        self.root = root
        self.nodes = dict(nodes)
        self.children: dict[str, list[str]] = {name: [] for name in nodes}
        self.parent: dict[str, str] = {}
        for edge in edges:
            if len(edge) != 2:
                raise TreeRoutingError(f"edge must be a pair, got {edge!r}")
            parent, child = str(edge[0]), str(edge[1])
            if parent not in nodes or child not in nodes:
                raise TreeRoutingError(f"edge {parent!r}->{child!r} references an unselected node")
            if child == root:
                raise TreeRoutingError("root cannot have a parent")
            if child in self.parent:
                raise TreeRoutingError(f"node {child!r} has more than one parent")
            self.parent[child] = parent
            self.children[parent].append(child)
        reachable = set()
        stack = [root]
        while stack:
            name = stack.pop()
            if name in reachable:
                raise TreeRoutingError(f"cycle detected at {name!r}")
            reachable.add(name)
            stack.extend(self.children[name])
        if reachable != set(nodes):
            missing = sorted(set(nodes) - reachable)
            raise TreeRoutingError(f"selected nodes not reachable from root {root!r}: {missing}")
        self.events: list[RouteEvent] = []
        self._cache: dict[tuple[str, str], Any] = {}

    def locate(self, capability: str) -> list[str]:
        """Return the root-to-owner path for ``capability``; raise if absent."""

        def walk(name: str, path: list[str]) -> list[str] | None:
            node = self.nodes[name]
            if _supports(node, capability):
                return path + [name]
            for child in self.children[name]:
                found = walk(child, path + [name])
                if found is not None:
                    return found
            return None

        path = walk(self.root, [])
        if path is None:
            raise TreeRoutingError(
                f"no selected agent reachable from root {self.root!r} serves {capability!r}"
            )
        return path

    def _call(self, capability: str, kind: str, evidence: ImageEvidence, fn):
        key = (capability, kind)
        if key in self._cache:
            return self._cache[key]
        path = self.locate(capability)
        owner = self.nodes[path[-1]]
        value = fn(owner)
        self._cache[key] = value
        self.events.append(
            RouteEvent(capability=capability, kind=kind, path=path, served_by=owner.name)
        )
        return value

    # -- CapabilityProvider protocol ---------------------------------------
    def color_labels(self, evidence: ImageEvidence):
        return self._call("color", "labels", evidence, lambda n: n.provider.color_labels(evidence))

    def shape_labels(self, evidence: ImageEvidence):
        return self._call("shape", "labels", evidence, lambda n: n.provider.shape_labels(evidence))

    def spatial_labels(self, evidence: ImageEvidence):
        return self._call(
            "spatial", "labels", evidence, lambda n: n.provider.spatial_labels(evidence)
        )

    def predict_count(self, evidence: ImageEvidence, query):
        return self._call(
            "count", "count", evidence, lambda n: n.provider.predict_count(evidence, query)
        )

    def predict_exist(self, evidence: ImageEvidence, query):
        return self._call(
            "exist", "exist", evidence, lambda n: n.provider.predict_exist(evidence, query)
        )


@dataclass
class TreeExecutionResult:
    task_id: str
    answer: str | None
    answer_type: str | None
    gold: str | None
    correct: bool | None
    root: str
    selected: list[str]
    edges: list[list[str]]
    route: list[dict[str, Any]] = field(default_factory=list)
    execution_failed: bool = False
    category: str | None = None
    detail: str | None = None
    node: int | None = None
    program: list[dict[str, Any]] = field(default_factory=list)
    route_provider: RoutedTreeProvider | None = None

    def as_dict(self, *, include_route_provider: bool = False) -> dict[str, Any]:
        out = {
            "task_id": self.task_id,
            "answer": self.answer,
            "answer_type": self.answer_type,
            "gold": self.gold,
            "correct": self.correct,
            "execution_failed": self.execution_failed,
            "category": self.category,
            "detail": self.detail,
            "node": self.node,
            "root": self.root,
            "selected": list(self.selected),
            "edges": [list(e) for e in self.edges],
            "route": list(self.route),
            "program": list(self.program),
        }
        if include_route_provider:
            out["route_provider"] = self.route_provider
        return out


def execute_tree_program(
    *,
    task_id: str,
    program: Sequence[Mapping[str, Any]],
    evidence: ImageEvidence,
    root: str,
    nodes: Mapping[str, PeerNode],
    edges: Sequence[Sequence[str]],
    gold: str | None = None,
    qa_id: str | None = None,
    check_root_owns_answer: bool = True,
) -> TreeExecutionResult:
    """Run one CLEVR program over a selected tree of per-capability agents.

    The root is the answer owner.  Its capability must be the capability needed
    by the final program function (color-root for a ``query_color`` task, etc.);
    otherwise the result is rejected rather than silently answered by a
    non-root agent.
    """
    root_node = nodes.get(root)
    if root_node is None:
        raise TreeRoutingError(f"root {root!r} is not among the selected nodes")
    final_cap = _final_capability(program)
    if check_root_owns_answer and final_cap is not None and final_cap != root_node.capability:
        raise TreeRoutingError(
            f"root {root!r} owns {root_node.capability!r}, but the final program function "
            f"needs {final_cap!r}; the answer owner must be the root"
        )
    provider = RoutedTreeProvider(root=root, nodes=nodes, edges=edges)
    executor = ProgramExecutor(provider)
    result = TreeExecutionResult(
        task_id=task_id,
        answer=None,
        answer_type=None,
        gold=gold,
        correct=None,
        root=root,
        selected=list(nodes),
        edges=[list(e) for e in edges],
        program=[dict(step) for step in program],
        route_provider=provider,
    )
    try:
        execution = executor.execute(program, evidence, qa_id=qa_id or task_id, keep_trace=True)
    except ExecutionError as exc:
        result.execution_failed = True
        result.category = exc.category
        result.detail = exc.detail
        result.node = exc.node
    else:
        result.answer = execution.answer
        result.answer_type = execution.answer_type
        result.correct = None if gold is None else execution.answer == gold
    result.route = [event.as_dict() for event in provider.events]
    return result


__all__ = [
    "IMAGE_CAPABILITIES",
    "QUERY_CAPABILITIES",
    "PeerNode",
    "RoutedTreeProvider",
    "RouteEvent",
    "TreeExecutionResult",
    "TreeRoutingError",
    "execute_tree_program",
]
