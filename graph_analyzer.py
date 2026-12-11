from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import db


def build_graph_analysis(export_local: bool = False) -> dict[str, Any]:
    """
    Graphify-inspired structural analyzer over Neon's Knowledge Graph (pure Python, <100ms, $0):
    - God Nodes (highest degree centrality hubs)
    - Topic Communities (deterministic Label Propagation on entity co-occurrence)
    - Cross-Domain Bridges (entities linking multiple communities)
    Stores compact snapshot (~250 tokens) in Neon `graph_snapshots` for Groq agents.
    """
    with db.get_conn() as conn:
        entities = conn.execute("SELECT id, name, entity_type, norm_name FROM kg_entities").fetchall()
        edges = conn.execute("SELECT tweet_id, entity_id, relation FROM kg_edges").fetchall()

    if not entities or not edges:
        return {"god_nodes": [], "communities": [], "bridges": [], "summary_text": "Graph is empty."}

    ent_by_id = {e["id"]: e for e in entities}
    tweet_to_ents: dict[str, set[int]] = defaultdict(set)
    ent_degree: Counter[int] = Counter()
    ent_rels: dict[int, Counter[str]] = defaultdict(Counter)

    for ed in edges:
        eid = ed["entity_id"]
        if eid not in ent_by_id:
            continue
        tweet_to_ents[ed["tweet_id"]].add(eid)
        ent_degree[eid] += 1
        ent_rels[eid][ed["relation"]] += 1

    # Entity-to-entity co-occurrence graph (two entities linked if they share a bookmark)
    adj: dict[int, Counter[int]] = defaultdict(Counter)
    for eids in tweet_to_ents.values():
        elist = list(eids)
        for i in range(len(elist)):
            for j in range(i + 1, len(elist)):
                a, b = elist[i], elist[j]
                adj[a][b] += 1
                adj[b][a] += 1

    # 1. God Nodes (deduplicated by norm_name so 'Google' platform + concept never appear twice!)
    merged_gods: dict[str, dict[str, Any]] = {}
    for eid, deg in ent_degree.most_common(40):
        e = ent_by_id[eid]
        norm = e["norm_name"]
        if norm in ("unknown", "none", "null", ""):
            continue
        if norm in merged_gods:
            merged_gods[norm]["degree"] += deg
        else:
            merged_gods[norm] = {
                "id": eid,
                "name": e["name"],
                "type": e["entity_type"],
                "degree": deg,
                "top_relation": ent_rels[eid].most_common(1)[0][0] if ent_rels[eid] else "MENTIONS",
            }
    god_nodes = sorted(merged_gods.values(), key=lambda g: -g["degree"])[:12]

    # 2. Community Detection (deterministic weighted Label Propagation)
    labels = {eid: eid for eid in ent_by_id if ent_degree[eid] > 0}
    ordered_nodes = sorted(labels.keys(), key=lambda x: (-ent_degree[x], x))
    for _ in range(12):
        changed = False
        for node in ordered_nodes:
            neighbors = adj.get(node)
            if not neighbors:
                continue
            score_by_label: Counter[int] = Counter()
            for nb, w in neighbors.items():
                if nb in labels:
                    score_by_label[labels[nb]] += w
            if not score_by_label:
                continue
            best_label = min(score_by_label.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if best_label != labels[node]:
                labels[node] = best_label
                changed = True
        if not changed:
            break

    comm_members: dict[int, list[int]] = defaultdict(list)
    for node, lbl in labels.items():
        comm_members[lbl].append(node)

    communities = []
    for idx, (_, members) in enumerate(
        sorted(comm_members.items(), key=lambda kv: -len(kv[1]))[:8], 1
    ):
        if len(members) < 2:
            continue
        top_m = sorted(members, key=lambda x: -ent_degree[x])[:6]
        communities.append(
            {
                "id": idx,
                "size": len(members),
                "top_entities": [ent_by_id[m]["name"] for m in top_m],
            }
        )

    # 3. Cross-Domain Bridges (entities connected to >= 2 distinct communities)
    bridges = []
    for eid in ordered_nodes[:40]:
        nb_comms = {labels[nb] for nb in adj.get(eid, {}) if nb in labels and labels[nb] != labels[eid]}
        if len(nb_comms) >= 1:
            bridges.append(
                {
                    "name": ent_by_id[eid]["name"],
                    "type": ent_by_id[eid]["entity_type"],
                    "degree": ent_degree[eid],
                    "connects_communities": len(nb_comms) + 1,
                }
            )
    bridges.sort(key=lambda b: (-b["connects_communities"], -b["degree"]))
    bridges = bridges[:8]

    # 4. Compact Groq-ready topological summary (~200-250 tokens)
    god_str = ", ".join(f"{g['name']}({g['degree']})" for g in god_nodes[:8])
    comm_str = " | ".join(
        f"C{c['id']}({c['size']}): {', '.join(c['top_entities'][:4])}" for c in communities[:5]
    )
    bridge_str = ", ".join(f"{b['name']}({b['connects_communities']} clusters)" for b in bridges[:5])
    summary_text = (
        f"Graphify DB Topology ({len(ent_by_id)} entities, {len(edges)} edges):\n"
        f"- God Nodes (top hubs): {god_str}\n"
        f"- Topic Clusters: {comm_str}\n"
        f"- Cross-Domain Bridges: {bridge_str}"
    )

    with db.get_conn() as conn:
        conn.execute(
            """
            INSERT INTO graph_snapshots (id, god_nodes, communities, bridges, summary_text, updated_at)
            VALUES (1, %s::jsonb, %s::jsonb, %s::jsonb, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET
                god_nodes = EXCLUDED.god_nodes,
                communities = EXCLUDED.communities,
                bridges = EXCLUDED.bridges,
                summary_text = EXCLUDED.summary_text,
                updated_at = NOW();
            """,
            (json.dumps(god_nodes), json.dumps(communities), json.dumps(bridges), summary_text),
        )
        conn.commit()

    if export_local:
        out_dir = Path("graphify-out")
        out_dir.mkdir(exist_ok=True)
        graph_json = {
            "nodes": [
                {
                    "id": f"e_{e['id']}",
                    "label": e["name"],
                    "type": e["entity_type"],
                    "degree": ent_degree[e["id"]],
                    "community": labels.get(e["id"], 0),
                }
                for e in entities
                if ent_degree[e["id"]] > 0
            ],
            "links": [
                {"source": f"e_{a}", "target": f"e_{b}", "weight": w}
                for a, nbs in adj.items()
                for b, w in nbs.items()
                if a < b
            ],
            "god_nodes": god_nodes,
            "communities": communities,
            "bridges": bridges,
        }
        (out_dir / "graph.json").write_text(json.dumps(graph_json, indent=2), encoding="utf-8")
        report_md = (
            f"# Graphify Bookmark Knowledge Graph Report\n\n"
            f"{summary_text}\n\n"
            f"## God Nodes\n"
            + "\n".join(f"- **{g['name']}** (`{g['type']}`) — {g['degree']} links ({g['top_relation']})" for g in god_nodes)
            + "\n\n## Topic Communities\n"
            + "\n".join(f"- **Cluster {c['id']}** ({c['size']} entities): {', '.join(c['top_entities'])}" for c in communities)
            + "\n\n## Cross-Domain Bridges\n"
            + "\n".join(f"- **{b['name']}** (`{b['type']}`) — bridges {b['connects_communities']} clusters" for b in bridges)
            + "\n"
        )
        (out_dir / "GRAPH_REPORT.md").write_text(report_md, encoding="utf-8")

    return {
        "god_nodes": god_nodes,
        "communities": communities,
        "bridges": bridges,
        "summary_text": summary_text,
    }


def get_cached_summary() -> str:
    with db.get_conn() as conn:
        row = conn.execute("SELECT summary_text FROM graph_snapshots WHERE id = 1").fetchone()
        return row["summary_text"] if row and row.get("summary_text") else ""


def get_cached_snapshot() -> dict[str, Any] | None:
    with db.get_conn() as conn:
        return conn.execute("SELECT * FROM graph_snapshots WHERE id = 1").fetchone()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Graphify database topology snapshot in Neon")
    parser.add_argument("--export", action="store_true", help="Also export graphify-out/graph.json & GRAPH_REPORT.md")
    args = parser.parse_args()
    res = build_graph_analysis(export_local=args.export)
    print(res["summary_text"])


if __name__ == "__main__":
    main()
