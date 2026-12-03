"""Multi-agent distributed knowledge graph with 3 conflict-resolution schemes.

Supported strategies via `SharedKnowledgeGraph(strategy=...)`:
- "lww": Causal VectorClock ordering + Last-Writer-Wins baseline on conflicts.
- "versioning_consensus": VectorClock causal versioning + trust-weighted voting.
- "crdt": Pure state-based CRDT (OR-Set + PN-Counter) with order-invariant merge.
- "empirical": Heap-backed Dispute Queue + UCB1 execution-verified arbitration.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import heapq
import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from memory.crdt import ORSet, PNCounter, VectorClock
from memory.entry import MemoryEntry
from memory.graph import MemoryGraph


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.size == 0 or va.shape != vb.shape:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _stance_signature(entry: MemoryEntry) -> str:
    sign = "pos" if entry.outcome >= 0 else "neg"
    payload = f"{entry.kind}|{entry.task_type}|{sign}|{_norm_text(entry.content)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _default_topic_key(entry: MemoryEntry, topic_key: str | None) -> str:
    if topic_key:
        return topic_key
    if entry.kind == "rule":
        return f"rule:{entry.task_type}"
    ident = entry.task_id or _norm_text(entry.content)
    return f"exp:{entry.task_type}:{ident}"


@dataclass
class SharedRecord:
    record_id: str
    topic_key: str
    entry: MemoryEntry
    origin_agent: str
    version: int = 1
    vector_clock: VectorClock = field(default_factory=VectorClock)
    supporters: List[str] = field(default_factory=list)
    status: str = "active"  # "active" | "superseded" | "conflicted" | "disputed"
    created_seq: int = 0
    history: List[str] = field(default_factory=list)

    @property
    def stance_id(self) -> str:
        return _stance_signature(self.entry)


@dataclass
class ConflictEvent:
    event_id: str
    topic_key: str
    conflict_type: str
    record_a: str
    record_b: str
    strategy: str
    winner: Optional[str] = None
    resolution: str = "pending"


@dataclass
class Dispute:
    dispute_id: str
    topic_key: str
    arms: List[str] = field(default_factory=list)
    trials: Dict[str, int] = field(default_factory=dict)
    wins: Dict[str, int] = field(default_factory=dict)
    status: str = "open"  # "open" | "resolved"
    winner: Optional[str] = None

    @property
    def total_trials(self) -> int:
        return sum(self.trials.values())


def _detect_conflict(
    rec_a: SharedRecord,
    rec_b: SharedRecord,
    *,
    sim_threshold: float = 0.85,
) -> Optional[str]:
    ea, eb = rec_a.entry, rec_b.entry
    same_topic = rec_a.topic_key == rec_b.topic_key
    if ea.kind != eb.kind or ea.task_type != eb.task_type:
        return None

    if ea.kind == "rule":
        if _norm_text(ea.content) != _norm_text(eb.content):
            return "rule_contradiction"
        return None

    # Experience contradiction: same topic or high semantic similarity with opposing outcomes.
    if same_topic or _cosine(ea.embedding, eb.embedding) >= sim_threshold:
        opposite_outcome = (ea.outcome >= 0.3 and eb.outcome <= -0.3) or (
            ea.outcome <= -0.3 and eb.outcome >= 0.3
        )
        if opposite_outcome:
            return "outcome_contradiction"
        if same_topic and _norm_text(ea.content) != _norm_text(eb.content):
            if rec_a.vector_clock.compare(rec_b.vector_clock) == "concurrent":
                return "concurrent_version"
            return "experience_contradiction"
    return None


def _is_agreement(rec_a: SharedRecord, rec_b: SharedRecord) -> bool:
    if rec_a.entry.kind != rec_b.entry.kind or rec_a.entry.task_type != rec_b.entry.task_type:
        return False
    if rec_a.topic_key != rec_b.topic_key:
        return False
    same_content = _norm_text(rec_a.entry.content) == _norm_text(rec_b.entry.content)
    same_sign = (rec_a.entry.outcome >= 0) == (rec_b.entry.outcome >= 0)
    return same_content and same_sign


def _compact_entry(entry: MemoryEntry) -> dict:
    data = asdict(entry)
    emb = data.pop("embedding", [])
    data["embedding_dim"] = len(emb)
    return data


def _sync_records_to_memory(records: Iterable[SharedRecord], agent_id: str, memory) -> int:
    imported = 0
    for rec in records:
        if rec.status != "active":
            continue
        # Do not skip records just because agent_id endorsed later; import_entry is idempotent.
        if rec.origin_agent == agent_id and len(rec.supporters) <= 1:
            continue
        if memory.import_entry(rec.entry) is not None:
            imported += 1
    return imported


class VersioningConsensusGraph:
    """VectorClock versioning with either LWW baseline or trust-weighted consensus voting."""

    def __init__(
        self,
        *,
        use_consensus: bool = True,
        quorum_margin: float = 0.5,
        sim_threshold: float = 0.85,
    ) -> None:
        self.strategy = "versioning_consensus" if use_consensus else "lww"
        self._use_consensus = use_consensus
        self._quorum_margin = float(quorum_margin)
        self._sim_threshold = float(sim_threshold)

        self._seq = 0
        self._clocks: Dict[str, VectorClock] = {}
        self._trust: Dict[str, float] = {}
        self._records: Dict[str, SharedRecord] = {}
        self._topic_records: Dict[str, List[str]] = {}
        self._conflicts: List[ConflictEvent] = []
        self._graph = MemoryGraph()

    def trust_weight(self, agent_id: str) -> float:
        return self._trust.get(agent_id, 1.0)

    def set_trust_weight(self, agent_id: str, weight: float) -> None:
        self._trust[agent_id] = max(0.1, min(3.0, float(weight)))

    def record_agent_feedback(self, agent_id: str, success: bool) -> float:
        cur = self.trust_weight(agent_id)
        nxt = min(3.0, cur + 0.2) if success else max(0.1, cur * 0.7)
        self._trust[agent_id] = nxt
        return nxt

    def _next_clock(self, agent_id: str, base: VectorClock | None = None) -> VectorClock:
        cur = self._clocks.get(agent_id, VectorClock())
        if base is not None:
            cur = cur.merge(base)
        nxt = cur.tick(agent_id)
        self._clocks[agent_id] = nxt
        return nxt

    def _related_records(self, topic_key: str, entry: MemoryEntry) -> List[SharedRecord]:
        seen = set()
        out: List[SharedRecord] = []
        for rid in self._topic_records.get(topic_key, []):
            rec = self._records[rid]
            if rec.status in ("active", "conflicted"):
                seen.add(rid)
                out.append(rec)
        # Also detect cross-topic contradictions on same task_type
        for rid, rec in self._records.items():
            if rid in seen or rec.status not in ("active", "conflicted"):
                continue
            if rec.entry.kind == entry.kind and rec.entry.task_type == entry.task_type:
                out.append(rec)
        return out

    def _stance_weight(self, rec: SharedRecord) -> float:
        return sum(self.trust_weight(aid) for aid in rec.supporters)

    def _resolve_pool(self, pool: List[SharedRecord]) -> Optional[SharedRecord]:
        active_pool = [r for r in pool if r.status in ("active", "conflicted")]
        if not active_pool:
            return None
        if len(active_pool) == 1:
            active_pool[0].status = "active"
            return active_pool[0]

        ranked = sorted(
            active_pool,
            key=lambda r: (self._stance_weight(r), r.version, r.created_seq),
            reverse=True,
        )
        top = ranked[0]
        runner = ranked[1]
        margin = self._stance_weight(top) - self._stance_weight(runner)
        if margin >= self._quorum_margin:
            top.status = "active"
            for other in ranked[1:]:
                other.status = "superseded"
                self._graph.add_edge(top.record_id, other.record_id, "supersedes")
            return top

        # Tied / below quorum margin: keep both marked conflicted until another vote breaks the tie.
        for rec in ranked:
            rec.status = "conflicted"
        return None

    def _resolve_topic(self, topic_key: str) -> Optional[SharedRecord]:
        pool = [self._records[rid] for rid in self._topic_records.get(topic_key, [])]
        return self._resolve_pool(pool)

    def publish(
        self,
        agent_id: str,
        entry: MemoryEntry,
        *,
        topic_key: str | None = None,
        base_record_id: str | None = None,
    ) -> SharedRecord:
        tkey = _default_topic_key(entry, topic_key)
        base_rec = self._records.get(base_record_id) if base_record_id else None
        vc = self._next_clock(agent_id, base_rec.vector_clock if base_rec else None)

        self._seq += 1
        rid = f"vc_{self._seq}"
        candidate = SharedRecord(
            record_id=rid,
            topic_key=tkey,
            entry=deepcopy(entry),
            origin_agent=agent_id,
            version=1 if base_rec is None else base_rec.version + 1,
            vector_clock=vc,
            supporters=[agent_id],
            status="active",
            created_seq=self._seq,
            history=[base_rec.record_id] if base_rec else [],
        )

        # Check matching / conflicting existing records
        candidates = self._related_records(tkey, entry)

        # 1. Endorsement of an existing matching stance on the same topic
        for existing in candidates:
            if _is_agreement(existing, candidate):
                if agent_id not in existing.supporters:
                    existing.supporters.append(agent_id)
                existing.vector_clock = existing.vector_clock.merge(vc)
                existing.version += 1
                self._graph.add_node(agent_id, "concept")
                self._graph.add_edge(existing.record_id, agent_id, "endorsed_by")
                if self._use_consensus:
                    self._resolve_topic(tkey)
                return existing

        # Register new record in graph and topic index
        self._records[rid] = candidate
        self._topic_records.setdefault(tkey, []).append(rid)
        self._graph.add_node(rid, entry.kind)
        self._graph.add_node(tkey, "concept")
        self._graph.add_edge(rid, tkey, "about")

        # 2. Causal refinement of an explicitly referenced base record (v1 -> v2)
        if base_rec is not None and base_rec.status == "active" and vc.compare(base_rec.vector_clock) == "after":
            other_conflicts = [
                e for e in candidates
                if e.record_id != base_rec.record_id
                and _detect_conflict(e, candidate, sim_threshold=self._sim_threshold) is not None
            ]
            authorized = (
                _detect_conflict(base_rec, candidate, sim_threshold=self._sim_threshold) is None
                or agent_id in base_rec.supporters
                or len(base_rec.supporters) == 1
            )
            if authorized and not other_conflicts:
                base_rec.status = "superseded"
                self._graph.add_edge(rid, base_rec.record_id, "supersedes")
                return candidate

        # 3. Conflict detection & resolution
        conflicted_with: List[Tuple[SharedRecord, str]] = []
        for existing in candidates:
            ctype = _detect_conflict(existing, candidate, sim_threshold=self._sim_threshold)
            if ctype is not None:
                conflicted_with.append((existing, ctype))

        if not conflicted_with:
            return candidate

        for existing, ctype in conflicted_with:
            self._graph.add_edge(candidate.record_id, existing.record_id, "contradicts")
            self._graph.add_edge(existing.record_id, candidate.record_id, "contradicts")

        if not self._use_consensus:
            # LWW baseline: newest unconditionally supersedes older conflicting records
            for existing, ctype in conflicted_with:
                existing.status = "superseded"
                self._graph.add_edge(candidate.record_id, existing.record_id, "supersedes")
                self._conflicts.append(
                    ConflictEvent(
                        event_id=f"c_{len(self._conflicts) + 1}",
                        topic_key=tkey,
                        conflict_type=ctype,
                        record_a=existing.record_id,
                        record_b=candidate.record_id,
                        strategy="lww",
                        winner=candidate.record_id,
                        resolution="lww_overwrite",
                    )
                )
            return candidate

        pool = list({r.record_id: r for r in [candidate, *(e for e, _ in conflicted_with)]}.values())
        for rid in self._topic_records.get(tkey, []):
            rec = self._records[rid]
            if rec.record_id not in {p.record_id for p in pool}:
                pool.append(rec)
        winner = self._resolve_pool(pool)
        res_label = "consensus_winner" if winner is not None else "quorum_tie_pending"
        for existing, ctype in conflicted_with:
            self._conflicts.append(
                ConflictEvent(
                    event_id=f"c_{len(self._conflicts) + 1}",
                    topic_key=tkey,
                    conflict_type=ctype,
                    record_a=existing.record_id,
                    record_b=candidate.record_id,
                    strategy="versioning_consensus",
                    winner=winner.record_id if winner else None,
                    resolution=res_label,
                )
            )
        return candidate

    def active_entries(self) -> List[SharedRecord]:
        return [r for r in self._records.values() if r.status == "active"]

    def current_topic_choices(self) -> Dict[str, SharedRecord]:
        choices: Dict[str, SharedRecord] = {}
        for tkey, rids in self._topic_records.items():
            recs = [self._records[rid] for rid in rids if self._records[rid].status != "superseded"]
            if not recs:
                recs = [self._records[rid] for rid in rids]
            if not recs:
                continue
            if self._use_consensus:
                best = max(recs, key=lambda r: (r.status == "active", self._stance_weight(r), r.created_seq))
            else:
                best = max(recs, key=lambda r: (r.status == "active", r.created_seq))
            choices[tkey] = best
        return choices

    def sync_to_memory(self, agent_id: str, memory) -> int:
        return _sync_records_to_memory(self.active_entries(), agent_id, memory)

    def conflicts(self) -> List[ConflictEvent]:
        return list(self._conflicts)

    def export_graph(self) -> dict:
        graph_data = self._graph.export()
        return {
            "strategy": self.strategy,
            "nodes": graph_data["nodes"],
            "edges": graph_data["edges"],
            "records": {
                rid: {
                    "record_id": r.record_id,
                    "topic_key": r.topic_key,
                    "origin_agent": r.origin_agent,
                    "version": r.version,
                    "vector_clock": r.vector_clock.to_dict(),
                    "supporters": list(r.supporters),
                    "status": r.status,
                    "entry": _compact_entry(r.entry),
                }
                for rid, r in self._records.items()
            },
            "conflicts": [asdict(c) for c in self._conflicts],
        }

    def stats(self) -> dict:
        active = sum(1 for r in self._records.values() if r.status == "active")
        superseded = sum(1 for r in self._records.values() if r.status == "superseded")
        conflicted = sum(1 for r in self._records.values() if r.status == "conflicted")
        return {
            "strategy": self.strategy,
            "total_records": len(self._records),
            "active_records": active,
            "superseded_records": superseded,
            "conflicted_records": conflicted,
            "conflict_events": len(self._conflicts),
            "agents": dict(sorted(self._trust.items())),
        }


@dataclass
class _CRDTReplica:
    agent_id: str
    records_set: ORSet = field(default_factory=ORSet)
    edges_set: ORSet = field(default_factory=ORSet)
    evidence: Dict[str, PNCounter] = field(default_factory=dict)
    payloads: Dict[str, SharedRecord] = field(default_factory=dict)
    seq: int = 0


class CRDTKnowledgeGraph:
    """State-based CRDT knowledge graph using OR-Set + per-stance PN-Counter."""

    strategy = "crdt"

    def __init__(self, *, sim_threshold: float = 0.85) -> None:
        self._sim_threshold = float(sim_threshold)
        self._replicas: Dict[str, _CRDTReplica] = {}

    def _replica(self, agent_id: str) -> _CRDTReplica:
        rep = self._replicas.get(agent_id)
        if rep is None:
            rep = _CRDTReplica(agent_id=agent_id)
            self._replicas[agent_id] = rep
        return rep

    def _canonical_record_id(self, tkey: str, entry: MemoryEntry) -> str:
        sig = _stance_signature(entry)
        topic_hash = hashlib.sha1(tkey.encode("utf-8")).hexdigest()[:8]
        return f"crdt_{topic_hash}_{sig}"

    def publish(
        self,
        agent_id: str,
        entry: MemoryEntry,
        *,
        topic_key: str | None = None,
        base_record_id: str | None = None,
    ) -> SharedRecord:
        del base_record_id
        rep = self._replica(agent_id)
        rep.seq += 1
        tkey = _default_topic_key(entry, topic_key)
        rid = self._canonical_record_id(tkey, entry)
        tag = f"{agent_id}:{rep.seq}"
        rep.records_set.add(rid, tag)
        rep.edges_set.add((rid, tkey, "about"), tag)

        counter = rep.evidence.setdefault(rid, PNCounter())
        if entry.outcome >= 0:
            counter.inc(agent_id, 1)
        else:
            counter.dec(agent_id, 1)

        existing = rep.payloads.get(rid)
        if existing is None:
            rep.payloads[rid] = SharedRecord(
                record_id=rid,
                topic_key=tkey,
                entry=deepcopy(entry),
                origin_agent=agent_id,
                version=1,
                supporters=[agent_id],
                status="active",
                created_seq=rep.seq,
            )
        else:
            if agent_id not in existing.supporters:
                existing.supporters.append(agent_id)
                existing.supporters.sort()
            existing.version += 1
        return rep.payloads[rid]

    def endorse(self, agent_id: str, record_id: str, positive: bool = True) -> None:
        rep = self._replica(agent_id)
        counter = rep.evidence.setdefault(record_id, PNCounter())
        if positive:
            counter.inc(agent_id, 1)
        else:
            counter.dec(agent_id, 1)

    def remove(self, agent_id: str, record_id: str) -> None:
        rep = self._replica(agent_id)
        rep.records_set.remove(record_id)

    def merge_replicas(self, target_agent: str, source_agent: str) -> None:
        """One-way state merge target <- merge(target, source) with full lattice properties."""
        dst = self._replica(target_agent)
        src = self._replica(source_agent)

        dst.records_set = dst.records_set.merge(src.records_set)
        dst.edges_set = dst.edges_set.merge(src.edges_set)

        for rid in dst.evidence.keys() | src.evidence.keys():
            c_dst = dst.evidence.get(rid, PNCounter())
            c_src = src.evidence.get(rid, PNCounter())
            dst.evidence[rid] = c_dst.merge(c_src)

        for rid, srec in src.payloads.items():
            if rid not in dst.payloads:
                dst.payloads[rid] = deepcopy(srec)
            else:
                drec = dst.payloads[rid]
                sup = sorted(set(drec.supporters) | set(srec.supporters))
                drec.supporters = sup
                drec.origin_agent = min(drec.origin_agent, srec.origin_agent)
                drec.version = len(sup)

    def sync_all(self, order: Sequence[Tuple[str, str]] | None = None) -> None:
        """Synchronize replicas. If order is omitted, converges all replicas via pairwise merge."""
        if order is not None:
            for dst, src in order:
                self.merge_replicas(dst, src)
            return
        agents = sorted(self._replicas)
        if len(agents) < 2:
            return
        hub = agents[0]
        for aid in agents[1:]:
            self.merge_replicas(hub, aid)
        for aid in agents[1:]:
            self.merge_replicas(aid, hub)

    def replica_state_digest(self, agent_id: str) -> dict:
        rep = self._replica(agent_id)
        live_ids = sorted(rep.records_set.values())
        live_edges = sorted(rep.edges_set.values())
        counters = {
            rid: rep.evidence[rid].to_dict()
            for rid in live_ids
            if rid in rep.evidence
        }
        return {
            "live_ids": live_ids,
            "live_edges": [list(e) for e in live_edges],
            "counters": counters,
        }

    def _resolved_view(self, agent_id: str | None = None) -> Dict[str, SharedRecord]:
        if agent_id is not None:
            rep = self._replica(agent_id)
            live_ids = rep.records_set.values()
            payloads = rep.payloads
            evidence = rep.evidence
        else:
            # Global lattice view across all replicas without mutating them
            merged_set = ORSet()
            merged_ev: Dict[str, PNCounter] = {}
            payloads = {}
            for rep in self._replicas.values():
                merged_set = merged_set.merge(rep.records_set)
                for rid, cnt in rep.evidence.items():
                    merged_ev[rid] = merged_ev.get(rid, PNCounter()).merge(cnt)
                for rid, rec in rep.payloads.items():
                    if rid not in payloads:
                        payloads[rid] = deepcopy(rec)
                    else:
                        sup = sorted(set(payloads[rid].supporters) | set(rec.supporters))
                        payloads[rid].supporters = sup
            live_ids = merged_set.values()
            evidence = merged_ev

        by_topic: Dict[str, List[SharedRecord]] = {}
        for rid in sorted(live_ids):
            rec = payloads.get(rid)
            if rec is None:
                continue
            by_topic.setdefault(rec.topic_key, []).append(deepcopy(rec))

        winners: Dict[str, SharedRecord] = {}
        for tkey, recs in by_topic.items():
            best = max(
                recs,
                key=lambda r: (
                    evidence.get(r.record_id, PNCounter()).value,
                    evidence.get(r.record_id, PNCounter()).win_rate,
                    r.record_id,
                ),
            )
            best.status = "active"
            winners[tkey] = best
        return winners

    def active_entries(self, agent_id: str | None = None) -> List[SharedRecord]:
        return list(self._resolved_view(agent_id).values())

    def current_topic_choices(self, agent_id: str | None = None) -> Dict[str, SharedRecord]:
        return self._resolved_view(agent_id)

    def sync_to_memory(self, agent_id: str, memory) -> int:
        return _sync_records_to_memory(self.active_entries(agent_id), agent_id, memory)

    def conflicts(self) -> List[ConflictEvent]:
        by_topic: Dict[str, List[str]] = {}
        merged_set = ORSet()
        payloads: Dict[str, SharedRecord] = {}
        for rep in self._replicas.values():
            merged_set = merged_set.merge(rep.records_set)
            for rid, rec in rep.payloads.items():
                payloads.setdefault(rid, rec)
        for rid in sorted(merged_set.values()):
            if rid in payloads:
                by_topic.setdefault(payloads[rid].topic_key, []).append(rid)

        winners = self._resolved_view()
        events: List[ConflictEvent] = []
        for tkey, rids in sorted(by_topic.items()):
            if len(rids) > 1:
                events.append(
                    ConflictEvent(
                        event_id=f"crdt_c_{len(events) + 1}",
                        topic_key=tkey,
                        conflict_type="crdt_multi_stance",
                        record_a=rids[0],
                        record_b=rids[1],
                        strategy="crdt",
                        winner=winners[tkey].record_id if tkey in winners else None,
                        resolution="pn_counter_rank",
                    )
                )
        return events

    def export_graph(self) -> dict:
        graph = MemoryGraph()
        merged_set = ORSet()
        merged_edges = ORSet()
        merged_ev: Dict[str, PNCounter] = {}
        payloads: Dict[str, SharedRecord] = {}
        for rep in self._replicas.values():
            merged_set = merged_set.merge(rep.records_set)
            merged_edges = merged_edges.merge(rep.edges_set)
            for rid, cnt in rep.evidence.items():
                merged_ev[rid] = merged_ev.get(rid, PNCounter()).merge(cnt)
            for rid, rec in rep.payloads.items():
                payloads.setdefault(rid, rec)

        for rid in sorted(merged_set.values()):
            rec = payloads[rid]
            graph.add_node(rid, rec.entry.kind)
        for src, dst, etype in sorted(merged_edges.values()):
            graph.add_node(dst, "concept")
            graph.add_edge(src, dst, etype)
        exported = graph.export()
        return {
            "strategy": self.strategy,
            "nodes": exported["nodes"],
            "edges": exported["edges"],
            "counters": {rid: merged_ev[rid].to_dict() for rid in sorted(merged_set.values()) if rid in merged_ev},
            "conflicts": [asdict(c) for c in self.conflicts()],
        }

    def stats(self) -> dict:
        return {
            "strategy": self.strategy,
            "replicas": sorted(self._replicas),
            "active_topics": len(self._resolved_view()),
            "conflict_events": len(self.conflicts()),
        }


class EmpiricalArbitrationGraph:
    """Heap-priority Dispute Queue + UCB1 empirical validation for resolving conflicts."""

    strategy = "empirical"

    def __init__(
        self,
        *,
        min_trials_per_arm: int = 3,
        win_margin: float = 0.25,
        max_trials: int = 16,
        explore_c: float = 1.0,
        sim_threshold: float = 0.85,
    ) -> None:
        self._min_trials_per_arm = int(min_trials_per_arm)
        self._win_margin = float(win_margin)
        self._max_trials = int(max_trials)
        self._explore_c = float(explore_c)
        self._sim_threshold = float(sim_threshold)

        self._seq = 0
        self._records: Dict[str, SharedRecord] = {}
        self._topic_records: Dict[str, List[str]] = {}
        self._disputes: Dict[str, Dispute] = {}
        self._topic_dispute: Dict[str, str] = {}
        self._dispute_heap: List[Tuple[int, int, str]] = []
        self._conflicts: List[ConflictEvent] = []
        self._graph = MemoryGraph()

    def publish(
        self,
        agent_id: str,
        entry: MemoryEntry,
        *,
        topic_key: str | None = None,
        base_record_id: str | None = None,
    ) -> SharedRecord:
        del base_record_id
        tkey = _default_topic_key(entry, topic_key)
        self._seq += 1
        rid = f"emp_{self._seq}"
        candidate = SharedRecord(
            record_id=rid,
            topic_key=tkey,
            entry=deepcopy(entry),
            origin_agent=agent_id,
            version=1,
            supporters=[agent_id],
            status="active",
            created_seq=self._seq,
        )

        existing_pool = [
            self._records[x]
            for x in self._topic_records.get(tkey, [])
            if self._records[x].status in ("active", "disputed")
        ]

        for existing in existing_pool:
            if _is_agreement(existing, candidate):
                if agent_id not in existing.supporters:
                    existing.supporters.append(agent_id)
                existing.version += 1
                self._graph.add_node(agent_id, "concept")
                self._graph.add_edge(existing.record_id, agent_id, "endorsed_by")
                return existing

        self._records[rid] = candidate
        self._topic_records.setdefault(tkey, []).append(rid)
        self._graph.add_node(rid, entry.kind)
        self._graph.add_node(tkey, "concept")
        self._graph.add_edge(rid, tkey, "about")

        # Check conflict against same topic or high-similarity same-task_type records
        conflicted: List[Tuple[SharedRecord, str]] = []
        for other_rid, other in self._records.items():
            if other_rid == rid or other.status not in ("active", "disputed"):
                continue
            ctype = _detect_conflict(other, candidate, sim_threshold=self._sim_threshold)
            if ctype is not None:
                conflicted.append((other, ctype))

        if not conflicted:
            return candidate

        # Create or join Dispute for tkey
        candidate.status = "disputed"
        did = self._topic_dispute.get(tkey)
        if did is None or self._disputes[did].status != "open":
            did = f"disp_{len(self._disputes) + 1}"
            arms: List[str] = []
            for other, _ in conflicted:
                other.status = "disputed"
                if other.record_id not in arms:
                    arms.append(other.record_id)
            arms.append(rid)
            dispute = Dispute(
                dispute_id=did,
                topic_key=tkey,
                arms=arms,
                trials={a: 0 for a in arms},
                wins={a: 0 for a in arms},
            )
            self._disputes[did] = dispute
            self._topic_dispute[tkey] = did
            heapq.heappush(self._dispute_heap, (0, len(self._disputes), did))
        else:
            dispute = self._disputes[did]
            if rid not in dispute.arms:
                dispute.arms.append(rid)
                dispute.trials[rid] = 0
                dispute.wins[rid] = 0
            heapq.heappush(self._dispute_heap, (dispute.total_trials, self._seq, did))

        for other, ctype in conflicted:
            self._graph.add_edge(rid, other.record_id, "contradicts")
            self._graph.add_edge(other.record_id, rid, "contradicts")
            self._conflicts.append(
                ConflictEvent(
                    event_id=f"c_{len(self._conflicts) + 1}",
                    topic_key=tkey,
                    conflict_type=ctype,
                    record_a=other.record_id,
                    record_b=rid,
                    strategy="empirical",
                    winner=None,
                    resolution="queued_for_ucb_trial",
                )
            )
        return candidate

    def open_disputes(self) -> List[Dispute]:
        return [d for d in self._disputes.values() if d.status == "open"]

    def _ucb_score(self, dispute: Dispute, arm_id: str) -> float:
        t = dispute.trials.get(arm_id, 0)
        w = dispute.wins.get(arm_id, 0)
        mean = (w + 1.0) / (t + 2.0)
        bonus = self._explore_c * math.sqrt(math.log(dispute.total_trials + 2.0) / (t + 1.0))
        return mean + bonus

    def select_for_trial(self, topic_key: str | None = None) -> Optional[Tuple[str, SharedRecord]]:
        dispute: Optional[Dispute] = None
        if topic_key is not None:
            did = self._topic_dispute.get(topic_key)
            if did and self._disputes[did].status == "open":
                dispute = self._disputes[did]
        else:
            while self._dispute_heap:
                trials_snap, seq, did = heapq.heappop(self._dispute_heap)
                cand = self._disputes.get(did)
                if cand is None or cand.status != "open":
                    continue
                if trials_snap != cand.total_trials:
                    heapq.heappush(self._dispute_heap, (cand.total_trials, seq, did))
                    continue
                dispute = cand
                heapq.heappush(self._dispute_heap, (cand.total_trials, seq, did))
                break

        if dispute is None or not dispute.arms:
            return None

        undersampled = [aid for aid in dispute.arms if dispute.trials.get(aid, 0) < self._min_trials_per_arm]
        pool = undersampled if undersampled else dispute.arms
        chosen_id = max(pool, key=lambda aid: (self._ucb_score(dispute, aid), -dispute.trials.get(aid, 0), aid))
        return dispute.dispute_id, self._records[chosen_id]

    def submit_trial_outcome(self, dispute_id: str, record_id: str, success: bool) -> Dispute:
        dispute = self._disputes[dispute_id]
        if dispute.status != "open":
            return dispute
        dispute.trials[record_id] = dispute.trials.get(record_id, 0) + 1
        if success:
            dispute.wins[record_id] = dispute.wins.get(record_id, 0) + 1
        self._seq += 1
        heapq.heappush(self._dispute_heap, (dispute.total_trials, self._seq, dispute_id))

        all_sampled = all(dispute.trials.get(a, 0) >= self._min_trials_per_arm for a in dispute.arms)
        if not all_sampled and dispute.total_trials < self._max_trials:
            return dispute

        def emp_rate(aid: str) -> float:
            tr = dispute.trials.get(aid, 0)
            return (dispute.wins.get(aid, 0) / tr) if tr > 0 else 0.0

        ranked = sorted(
            dispute.arms,
            key=lambda a: (emp_rate(a), dispute.wins.get(a, 0), -dispute.trials.get(a, 0), a),
            reverse=True,
        )
        best = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        margin = emp_rate(best) - (emp_rate(runner) if runner else 0.0)

        if margin >= self._win_margin or dispute.total_trials >= self._max_trials:
            dispute.status = "resolved"
            dispute.winner = best
            self._records[best].status = "active"
            self._graph.add_node("empirical_verifier", "concept")
            self._graph.add_edge(best, "empirical_verifier", "verified_by")
            for loser in ranked[1:]:
                self._records[loser].status = "superseded"
                self._graph.add_edge(best, loser, "supersedes")
            for ev in self._conflicts:
                if ev.topic_key == dispute.topic_key and ev.winner is None:
                    ev.winner = best
                    ev.resolution = "empirical_ucb_verified"
        return dispute

    def active_entries(self) -> List[SharedRecord]:
        return [r for r in self._records.values() if r.status == "active"]

    def current_topic_choices(self) -> Dict[str, SharedRecord]:
        choices: Dict[str, SharedRecord] = {}
        for tkey, rids in self._topic_records.items():
            did = self._topic_dispute.get(tkey)
            if did and did in self._disputes:
                disp = self._disputes[did]
                if disp.status == "resolved" and disp.winner is not None:
                    choices[tkey] = self._records[disp.winner]
                    continue
                if disp.total_trials > 0:
                    best_arm = max(
                        disp.arms,
                        key=lambda a: (
                            (disp.wins.get(a, 0) / disp.trials[a]) if disp.trials.get(a, 0) > 0 else -1.0,
                            len(self._records[a].supporters),
                            a,
                        ),
                    )
                    choices[tkey] = self._records[best_arm]
                    continue
            recs = [self._records[rid] for rid in rids]
            choices[tkey] = max(recs, key=lambda r: (r.status == "active", len(r.supporters), r.created_seq))
        return choices

    def sync_to_memory(self, agent_id: str, memory) -> int:
        return _sync_records_to_memory(self.active_entries(), agent_id, memory)

    def conflicts(self) -> List[ConflictEvent]:
        return list(self._conflicts)

    def export_graph(self) -> dict:
        exported = self._graph.export()
        return {
            "strategy": self.strategy,
            "nodes": exported["nodes"],
            "edges": exported["edges"],
            "disputes": [asdict(d) for d in self._disputes.values()],
            "conflicts": [asdict(c) for c in self._conflicts],
        }

    def stats(self) -> dict:
        return {
            "strategy": self.strategy,
            "total_records": len(self._records),
            "active_records": sum(1 for r in self._records.values() if r.status == "active"),
            "disputed_records": sum(1 for r in self._records.values() if r.status == "disputed"),
            "open_disputes": len(self.open_disputes()),
            "resolved_disputes": sum(1 for d in self._disputes.values() if d.status == "resolved"),
            "conflict_events": len(self._conflicts),
        }


def SharedKnowledgeGraph(strategy: str = "versioning_consensus", **kwargs):
    """Factory creating one of the distributed multi-agent memory sharing graphs."""
    if strategy == "lww":
        return VersioningConsensusGraph(use_consensus=False, **kwargs)
    if strategy == "versioning_consensus":
        return VersioningConsensusGraph(use_consensus=True, **kwargs)
    if strategy == "crdt":
        return CRDTKnowledgeGraph(**kwargs)
    if strategy == "empirical":
        return EmpiricalArbitrationGraph(**kwargs)
    raise ValueError(f"Unknown multi-agent strategy: {strategy}")
