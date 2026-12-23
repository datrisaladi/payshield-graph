"""Heterogeneous entity graph builder, leakage-safe graph features, and k-hop GraphRAG context."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

from payshield.config import GRAPH_FEATURES


def compute_point_in_time_graph_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[tuple[int, int]]]]:
    """Compute incremental graph features while iterating strictly forward in time.

    Also returns transaction-level edge lists connecting transactions that share an entity
    (seller, buyer, device, ip, or card) within recent history, used by the PyTorch GNN.
    """
    n = len(df)
    out = np.zeros((n, len(GRAPH_FEATURES)), dtype=np.float32)

    seller_txs: dict[str, int] = defaultdict(int)
    buyer_txs: dict[str, int] = defaultdict(int)
    device_sellers: dict[str, set[str]] = defaultdict(set)
    device_buyers: dict[str, set[str]] = defaultdict(set)
    ip_sellers: dict[str, set[str]] = defaultdict(set)
    ip_buyers: dict[str, set[str]] = defaultdict(set)
    card_sellers: dict[str, set[str]] = defaultdict(set)

    # Known chargeback events bucketed by resolution time (only visible once resolved_ts < current ts)
    entity_cb_events: dict[str, list[int]] = defaultdict(list)

    # Track last K transactions per entity so GNN edges stay sparse and chronological
    last_by_seller: dict[str, list[int]] = defaultdict(list)
    last_by_buyer: dict[str, list[int]] = defaultdict(list)
    last_by_device: dict[str, list[int]] = defaultdict(list)
    last_by_ip: dict[str, list[int]] = defaultdict(list)
    last_by_card: dict[str, list[int]] = defaultdict(list)

    edge_lists: dict[str, list[tuple[int, int]]] = {
        "seller": [],
        "buyer": [],
        "device": [],
        "ip": [],
        "card": [],
    }

    max_neighbors = 4

    for i, row in enumerate(df.itertuples(index=False)):
        ts = int(row.ts)
        s, b, d, ip, c = row.seller_id, row.buyer_id, row.device_id, row.ip_id, row.card_id

        # Only count chargebacks already confirmed strictly before ts
        cb_2hop = 0
        for ent in (s, b, d, ip, c):
            cb_2hop += sum(1 for rts in entity_cb_events.get(ent, ()) if rts < ts)

        ds_cnt = len(device_sellers[d])
        db_cnt = len(device_buyers[d])
        is_cnt = len(ip_sellers[ip])
        ib_cnt = len(ip_buyers[ip])
        cs_cnt = len(card_sellers[c])

        # Density proxy reflects multi-entity sharing without global graph leakage
        shared_pressure = (
            max(0, ds_cnt - 1) * 1.4
            + max(0, is_cnt - 1) * 1.2
            + max(0, cs_cnt - 1) * 1.0
            + min(db_cnt, 6) * 0.25
            + min(ib_cnt, 6) * 0.20
        )

        out[i] = [
            float(seller_txs[s]),
            float(buyer_txs[b]),
            float(ds_cnt),
            float(db_cnt),
            float(is_cnt),
            float(ib_cnt),
            float(cs_cnt),
            float(cb_2hop),
            float(min(shared_pressure, 15.0)),
        ]

        # Build directed causal edges (earlier_tx -> current_tx) so GNN never leaks future nodes
        for prev in last_by_seller[s][-max_neighbors:]:
            edge_lists["seller"].append((prev, i))
        for prev in last_by_buyer[b][-max_neighbors:]:
            edge_lists["buyer"].append((prev, i))
        for prev in last_by_device[d][-max_neighbors:]:
            edge_lists["device"].append((prev, i))
        for prev in last_by_ip[ip][-max_neighbors:]:
            edge_lists["ip"].append((prev, i))
        for prev in last_by_card[c][-max_neighbors:]:
            edge_lists["card"].append((prev, i))

        # Update incremental state after reading row features
        seller_txs[s] += 1
        buyer_txs[b] += 1
        device_sellers[d].add(s)
        device_buyers[d].add(b)
        ip_sellers[ip].add(s)
        ip_buyers[ip].add(b)
        card_sellers[c].add(s)

        if int(row.is_fraud) == 1 and pd.notna(row.label_confirm_ts):
            rts = int(row.label_confirm_ts)
            for ent in (s, b, d, ip, c):
                entity_cb_events[ent].append(rts)

        last_by_seller[s].append(i)
        last_by_buyer[b].append(i)
        last_by_device[d].append(i)
        last_by_ip[ip].append(i)
        last_by_card[c].append(i)

    return pd.DataFrame(out, columns=GRAPH_FEATURES, index=df.index), edge_lists


def build_entity_graph(df: pd.DataFrame) -> nx.Graph:
    """Build heterogeneous NetworkX entity graph linking transactions to accounts/assets.

    Every edge stores its timestamped events so `extract_khop_evidence(as_of_ts=...)` can show
    only what was known when a payment arrived.
    """
    G = nx.Graph()

    for row in df.itertuples(index=False):
        s_node = f"seller:{row.seller_id}"
        b_node = f"buyer:{row.buyer_id}"
        d_node = f"device:{row.device_id}"
        ip_node = f"ip:{row.ip_id}"
        c_node = f"card:{row.card_id}"

        G.add_node(s_node, node_type="seller", label=row.seller_id, country=row.seller_country, kyc=row.seller_kyc_status)
        G.add_node(b_node, node_type="buyer", label=row.buyer_id, country=row.buyer_home_country, kyc=row.buyer_kyc_status)
        G.add_node(d_node, node_type="device", label=row.device_id, emulator=int(row.device_is_emulator))
        G.add_node(ip_node, node_type="ip", label=row.ip_id, vpn=int(row.ip_is_vpn_proxy))
        G.add_node(c_node, node_type="card", label=row.card_id)

        # (payment time, time its fraud was confirmed or None)
        confirmed_ts = int(row.label_confirm_ts) if int(row.is_fraud) == 1 and pd.notna(row.label_confirm_ts) else None
        event = (int(row.ts), confirmed_ts)

        for u, v, rel in [
            (b_node, s_node, "PAID"),
            (b_node, d_node, "USED_DEVICE"),
            (s_node, d_node, "TOUCHED_DEVICE"),
            (b_node, ip_node, "USED_IP"),
            (s_node, ip_node, "TOUCHED_IP"),
            (b_node, c_node, "OWNS_CARD"),
            (c_node, s_node, "PAID_WITH"),
        ]:
            if G.has_edge(u, v):
                G[u][v]["events"].append(event)
            else:
                G.add_edge(u, v, relation=rel, events=[event])

    return G


def _edge_counts(data: dict, as_of_ts: int | None) -> tuple[int, int]:
    """Return (payments, confirmed frauds) on an edge as known at `as_of_ts` (None = everything)."""
    events = data.get("events")
    if events is None:
        return int(data.get("weight", 1)), int(data.get("confirmed_cb", 0))
    if as_of_ts is None:
        return len(events), sum(1 for _, confirmed in events if confirmed is not None)
    return (
        sum(1 for ts, _ in events if ts <= as_of_ts),
        sum(1 for _, confirmed in events if confirmed is not None and confirmed < as_of_ts),
    )


def _visible_neighbors(G: nx.Graph, node: str, as_of_ts: int | None) -> list[str]:
    return [n for n in G.neighbors(node) if _edge_counts(G[node][n], as_of_ts)[0] > 0]


def shared_seller_evidence(G: nx.Graph, device_id: str, ip_id: str, as_of_ts: int | None = None) -> dict[str, list[str]]:
    """Find sellers tied together by this device or IP.

    One buyer paying many sellers from their own device is ordinary shopping, so the device or IP
    must also have been used by at least two different buyers.
    """

    def sellers_sharing(asset_node: str) -> list[str]:
        if asset_node not in G:
            return []
        linked = _visible_neighbors(G, asset_node, as_of_ts)
        buyer_count = sum(1 for n in linked if G.nodes[n].get("node_type") == "buyer")
        if buyer_count < 2:
            return []
        return sorted(n.split(":", 1)[1] for n in linked if G.nodes[n].get("node_type") == "seller")

    return {
        "shared_device_sellers": sellers_sharing(f"device:{device_id}"),
        "shared_ip_sellers": sellers_sharing(f"ip:{ip_id}"),
    }


def extract_khop_evidence(
    G: nx.Graph,
    seller_id: str,
    buyer_id: str,
    device_id: str,
    ip_id: str,
    card_id: str,
    k: int = 2,
    max_nodes: int = 32,
    as_of_ts: int | None = None,
) -> dict:
    """Extract a bounded k-hop ego subgraph and human-readable ring signals for GraphRAG/UI.

    Pass the payment's own timestamp as `as_of_ts` to hide links and chargebacks from its future.
    """
    seeds = [
        f"seller:{seller_id}",
        f"buyer:{buyer_id}",
        f"device:{device_id}",
        f"ip:{ip_id}",
        f"card:{card_id}",
    ]
    visited: set[str] = set()
    frontier = {s for s in seeds if s in G}
    for _ in range(k):
        nxt: set[str] = set()
        for node in frontier:
            if node not in visited:
                visited.add(node)
                for nbr in _visible_neighbors(G, node, as_of_ts):
                    if nbr not in visited and len(visited) + len(nxt) < max_nodes:
                        nxt.add(nbr)
        frontier = nxt
        if len(visited) >= max_nodes:
            break
    visited.update(n for n in frontier if len(visited) < max_nodes)

    sub = G.subgraph(visited)
    sub_edges = []
    for u, v, d in sub.edges(data=True):
        weight, confirmed_cb = _edge_counts(d, as_of_ts)
        if weight > 0:
            sub_edges.append((u, v, d.get("relation", "LINK"), weight, confirmed_cb))
    linked_sellers = sorted(n.split(":", 1)[1] for n in sub.nodes if G.nodes[n].get("node_type") == "seller")
    linked_buyers = sorted(n.split(":", 1)[1] for n in sub.nodes if G.nodes[n].get("node_type") == "buyer")
    linked_cards = sorted(n.split(":", 1)[1] for n in sub.nodes if G.nodes[n].get("node_type") == "card")
    confirmed_cb_edges = sum(cb for *_, cb in sub_edges)

    emulator_devices = [n.split(":", 1)[1] for n in sub.nodes if G.nodes[n].get("node_type") == "device" and G.nodes[n].get("emulator") == 1]
    vpn_ips = [n.split(":", 1)[1] for n in sub.nodes if G.nodes[n].get("node_type") == "ip" and G.nodes[n].get("vpn") == 1]

    shared = shared_seller_evidence(G, device_id, ip_id, as_of_ts)

    nodes_payload = [
        {
            "id": n,
            "type": G.nodes[n].get("node_type", "unknown"),
            "label": G.nodes[n].get("label", n),
            "is_seed": n in seeds,
            "suspicious": bool(G.nodes[n].get("emulator") == 1 or G.nodes[n].get("vpn") == 1),
        }
        for n in sub.nodes
    ]
    edges_payload = [
        {
            "source": u,
            "target": v,
            "relation": relation,
            "weight": weight,
            "confirmed_cb": confirmed_cb,
        }
        for u, v, relation, weight, confirmed_cb in sub_edges
    ]

    return {
        "k": k,
        "node_count": len(nodes_payload),
        "edge_count": len(edges_payload),
        "linked_sellers": linked_sellers,
        "linked_buyers": linked_buyers,
        "linked_cards": linked_cards,
        **shared,
        "emulator_devices": emulator_devices,
        "vpn_ips": vpn_ips,
        "confirmed_cb_links": confirmed_cb_edges,
        "nodes": nodes_payload,
        "edges": edges_payload,
    }
