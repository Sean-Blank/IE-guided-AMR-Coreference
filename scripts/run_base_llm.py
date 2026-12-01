#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Few-shot Prompted LLM (e.g., GPT-4o) Baseline for MS-AMR & Little Prince Coreference Resolution.
Supports direct alignment with e2e-coref / amr-coref .jsonlines and official CoNLL-2012 scorer.pl.
"""

import argparse
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from openai import OpenAI

# ==============================================================================
# 1. 字段名映射配置
# ==============================================================================
FIELD_MAP = {
    "doc_key": "doc_key",          # 文档唯一ID字段名
    "sentences": "sentences",      # 按句切分的AMR节点概念列表: List[List[str]]
    "raw_text": "raw_sentences",   # 可选：原句文本列表 List[str] 或 List[List[str]]
    "penman": "amr_penman",        # 可选：若已存带节点对齐的PENMAN字符串列表
    "edges": "edges",              # 可选：图边列表，支持 [u, v, label] 或 [u, v]
    "clusters": "clusters",        # 金标准共指簇: List[List[[idx, idx]]] 或 List[List[int]]
}


class UnionFind:
    """并查集：对 LLM 预测的共指簇执行传递闭包合并，保证等价类不相交。"""
    def __init__(self) -> None:
        self.parent: Dict[int, int] = {}

    def find(self, x: int) -> int:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            if rx < ry:
                self.parent[ry] = rx
            else:
                self.parent[rx] = ry


def normalize_gold_clusters(raw_clusters: List) -> List[List[int]]:
    """兼容 [[i, i], [j, j]] (e2e-coref span格式) 与 [i, j] (纯节点索引格式)。"""
    norm_clusters: List[List[int]] = []
    for cluster in raw_clusters:
        nodes = []
        for item in cluster:
            if isinstance(item, list) or isinstance(item, tuple):
                nodes.append(int(item[0]))
            else:
                nodes.append(int(item))
        unique_nodes = sorted(set(nodes))
        if len(unique_nodes) >= 2:
            norm_clusters.append(unique_nodes)
    return norm_clusters


def reconstruct_indexed_penman(
    sent_node_ids: List[int],
    all_labels: List[str],
    edges: Optional[List] = None,
) -> str:
    """
    将单句内的全局节点索引与边重构为带显式全局ID (N0, N1, ...) 的类 PENMAN 结构。
    天然支持重入边（reentrancy）与有向环保护；若无边信息则退化为带编号节点序列。
    """
    node_set = set(sent_node_ids)
    if not sent_node_ids:
        return "()"

    if not edges:
        return " ".join(f"(N{ idx } / {all_labels[idx]})" for idx in sent_node_ids)

    adj: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    in_degree: Dict[int, int] = {idx: 0 for idx in sent_node_ids}

    for edge in edges:
        u, v = int(edge[0]), int(edge[1])
        rel = str(edge[2]) if len(edge) >= 3 else ":rel"
        if not rel.startswith(":"):
            rel = ":" + rel
        # 仅保留句内有向边用于单句AMR树渲染（忽略自环与跨句根连接边）
        if u in node_set and v in node_set and u != v:
            adj[u].append((rel, v))
            in_degree[v] = in_degree.get(v, 0) + 1

    visited: Set[int] = set()

    def dfs(u: int) -> str:
        visited.add(u)
        concept = all_labels[u]
        children_strs = []
        for rel, v in adj.get(u, []):
            if v in visited:
                # 标准 PENMAN 重入引用（仅输出节点ID）
                children_strs.append(f"{rel} N{v}")
            else:
                children_strs.append(f"{rel} {dfs(v)}")
        if children_strs:
            return f"(N{u} / {concept} " + " ".join(children_strs) + ")"
        return f"(N{u} / {concept})"

    # 优先从入度为 0 的句根节点出发；若存在多个连通分量则依次覆盖全部句内节点
    roots = [idx for idx in sent_node_ids if in_degree[idx] == 0]
    if not roots:
        roots = [sent_node_ids[0]]

    rendered_parts = []
    for r in roots:
        if r not in visited:
            rendered_parts.append(dfs(r))
    for idx in sent_node_ids:
        if idx not in visited:
            rendered_parts.append(dfs(idx))

    return " ".join(rendered_parts)


def format_document_for_llm(doc: Dict) -> Tuple[str, int]:
    """将整篇文档格式化为供 LLM 阅读的『原句 + 节点编号AMR图』文本，并返回总节点数。"""
    sents_nodes: List[List[str]] = doc[FIELD_MAP["sentences"]]
    all_labels = [lbl for sent in sents_nodes for lbl in sent]
    raw_sents = doc.get(FIELD_MAP["raw_text"], None)
    edges = doc.get(FIELD_MAP["edges"], None)

    lines = []
    global_idx = 0
    for s_idx, sent_concepts in enumerate(sents_nodes):
        sent_node_ids = list(range(global_idx, global_idx + len(sent_concepts)))
        global_idx += len(sent_concepts)

        if raw_sents and s_idx < len(raw_sents):
            raw_s = raw_sents[s_idx]
            text_str = " ".join(raw_s) if isinstance(raw_s, list) else str(raw_s)
            lines.append(f"Sentence {s_idx + 1} Text: {text_str}")

        amr_str = reconstruct_indexed_penman(sent_node_ids, all_labels, edges)
        lines.append(f"Sentence {s_idx + 1} AMR:  {amr_str}")

    return "\n".join(lines), global_idx


def build_messages(
    target_doc: Dict,
    few_shot_docs: List[Dict],
) -> Tuple[List[Dict[str, str]], int]:
    """构造 System Prompt + k-shot 示例 + 待测文档消息列表。"""
    system_prompt = (
        "You are an expert computational linguist specializing in multi-sentence "
        "Abstract Meaning Representation (AMR) coreference resolution.\n"
        "Given a document where each sentence is paired with its AMR graph and every "
        "AMR node is uniquely indexed as N0, N1, ..., identify all within-document "
        "coreference clusters across both entities (nouns, pronouns, named-entity "
        "person/organization concepts) and events (verbal predicates and coreferent "
        "nominal event concepts such as shoot-02 and incident).\n"
        "Rules:\n"
        "1. Only group concept nodes that refer to the exact same underlying entity or event.\n"
        "2. Exclude singleton mentions (every cluster must contain at least 2 node IDs).\n"
        "3. Use ONLY valid node IDs (e.g., \"N0\", \"N7\") present in the input document.\n"
        "4. Return strictly a JSON object with a single key \"clusters\" mapping to a list "
        "of lists of node ID strings, e.g., {\"clusters\": [[\"N1\", \"N7\"], [\"N0\", \"N6\"]]}."
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    for ex_doc in few_shot_docs:
        ex_input, _ = format_document_for_llm(ex_doc)
        gold_clusters = normalize_gold_clusters(ex_doc[FIELD_MAP["clusters"]])
        gold_json = json.dumps(
            {"clusters": [[f"N{idx}" for idx in c] for c in gold_clusters]}
        )
        messages.append({"role": "user", "content": ex_input})
        messages.append({"role": "assistant", "content": gold_json})

    target_input, total_nodes = format_document_for_llm(target_doc)
    messages.append({"role": "user", "content": target_input})
    return messages, total_nodes


def parse_and_clean_clusters(
    raw_json_str: str,
    total_nodes: int,
) -> Tuple[List[List[int]], int]:
    """解析 JSON 输出，过滤越界/幻觉节点，并用并查集执行传递闭包合并。"""
    hallucinated_count = 0
    try:
        data = json.loads(raw_json_str)
        raw_clusters = data.get("clusters", [])
    except Exception:
        return [], 0

    uf = UnionFind()
    valid_mentions: Set[int] = set()

    for cluster in raw_clusters:
        if not isinstance(cluster, list):
            continue
        parsed_ids = []
        for item in cluster:
            m = re.match(r"^[Nn]?(\d+)$", str(item).strip())
            if not m:
                hallucinated_count += 1
                continue
            idx = int(m.group(1))
            if 0 <= idx < total_nodes:
                parsed_ids.append(idx)
            else:
                hallucinated_count += 1

        unique_ids = sorted(set(parsed_ids))
        if len(unique_ids) >= 2:
            first = unique_ids[0]
            valid_mentions.add(first)
            for nxt in unique_ids[1:]:
                valid_mentions.add(nxt)
                uf.union(first, nxt)

    merged: Dict[int, List[int]] = defaultdict(list)
    for node_id in sorted(valid_mentions):
        merged[uf.find(node_id)].append(node_id)

    final_clusters = [c for c in merged.values() if len(c) >= 2]
    return final_clusters, hallucinated_count


def export_conll_files(
    docs: List[Dict],
    pred_clusters_per_doc: Dict[str, List[List[int]]],
    out_pred_path: str,
    existing_gold_conll: Optional[str] = None,
    out_generated_gold_path: Optional[str] = None,
) -> str:
    """
    导出 CoNLL-2012 格式预测文件。
    - 若提供 existing_gold_conll，则严格复用原金标准文件的头部与行列结构，仅替换最后一列共指标签；
    - 若未提供，则从 .jsonlines 同步生成配对的 gold.conll 与 pred.conll。
    """
    def build_node_to_tag(clusters: List[List[int]]) -> Dict[int, str]:
        mapping: Dict[int, str] = {}
        for cid, cluster in enumerate(clusters):
            for nid in cluster:
                mapping[nid] = f"({cid})"
        return mapping

    if existing_gold_conll and os.path.exists(existing_gold_conll):
        current_doc_key = None
        node_idx = 0
        node_tag_map: Dict[int, str] = {}
        out_lines = []

        with open(existing_gold_conll, "r", encoding="utf-8") as fin:
            for line in fin:
                stripped = line.strip()
                if stripped.startswith("#begin document"):
                    # 匹配括号内的 doc_key，如 #begin document (doc_1); part 000
                    m = re.search(r"\((.+?)\)", stripped)
                    current_doc_key = m.group(1) if m else stripped
                    node_idx = 0
                    # 支持精确匹配或子串后缀匹配 doc_key
                    matched_clusters = pred_clusters_per_doc.get(current_doc_key)
                    if matched_clusters is None:
                        for k, v in pred_clusters_per_doc.items():
                            if k in current_doc_key or current_doc_key in k:
                                matched_clusters = v
                                break
                    node_tag_map = build_node_to_tag(matched_clusters or [])
                    out_lines.append(line)
                elif stripped.startswith("#end document") or stripped == "":
                    out_lines.append(line)
                else:
                    parts = stripped.split()
                    parts[-1] = node_tag_map.get(node_idx, "-")
                    out_lines.append("\t".join(parts) + "\n")
                    node_idx += 1

        with open(out_pred_path, "w", encoding="utf-8") as fout:
            fout.writelines(out_lines)
        return existing_gold_conll

    # 若无现成 gold.conll，则从 jsonlines 自动构建双文件
    gold_path = out_generated_gold_path or (out_pred_path + ".gold")
    with open(gold_path, "w", encoding="utf-8") as fgold, open(
        out_pred_path, "w", encoding="utf-8"
    ) as fpred:
        for doc in docs:
            dkey = doc[FIELD_MAP["doc_key"]]
            gold_map = build_node_to_tag(
                normalize_gold_clusters(doc[FIELD_MAP["clusters"]])
            )
            pred_map = build_node_to_tag(pred_clusters_per_doc.get(dkey, []))

            header = f"#begin document ({dkey}); part 000\n"
            fgold.write(header)
            fpred.write(header)

            g_idx = 0
            for sent in doc[FIELD_MAP["sentences"]]:
                for s_tok_idx, concept in enumerate(sent):
                    safe_concept = str(concept).replace(" ", "_")
                    base_cols = f"{dkey}\t0\t{s_tok_idx}\t{safe_concept}\tNN\t*"
                    fgold.write(f"{base_cols}\t{gold_map.get(g_idx, '-')}\n")
                    fpred.write(f"{base_cols}\t{pred_map.get(g_idx, '-')}\n")
                    g_idx += 1
                fgold.write("\n")
                fpred.write("\n")

            fgold.write("#end document\n")
            fpred.write("#end document\n")

    return gold_path


def run_conll_scorer(scorer_pl: str, gold_conll: str, pred_conll: str) -> Dict[str, float]:
    """调用官方 CoNLL-2012 scorer.pl 计算 MUC, B3, CEAF_phi4 (ceafe) 及 Average F1。"""
    results: Dict[str, float] = {}
    for metric in ["muc", "bcub", "ceafe"]:
        cmd = ["perl", scorer_pl, metric, gold_conll, pred_conll, "none"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # 抓取最后一行 Coreference F1 百分比
        matches = re.findall(r"F1:\s*([0-9.]+)%", proc.stdout)
        if not matches:
            raise RuntimeError(f"Failed to parse {metric} output:\n{proc.stdout}")
        results[metric] = float(matches[-1])

    results["avg"] = (results["muc"] + results["bcub"] + results["ceafe"]) / 3.0
    return results


def load_jsonlines(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Prompted LLM Baseline for AMR Coref")
    parser.add_argument("--dev_jsonlines", type=str, required=True, help="MS-AMR dev .jsonlines (用于抽取 few-shot 示例)")
    parser.add_argument("--test_jsonlines", type=str, required=True, help="MS-AMR 或 LP test .jsonlines")
    parser.add_argument("--gold_conll", type=str, default=None, help="可选：原仓库现成的 test.gold.conll 路径")
    parser.add_argument("--scorer_path", type=str, default="scorer.pl", help="CoNLL-2012 官方 scorer.pl 路径")
    parser.add_argument("--out_pred", type=str, default="llm_pred.conll", help="输出的预测 CoNLL 文件路径")
    parser.add_argument("--model", type=str, default="gpt-4o-2024-08-06", help="调用的 LLM 模型名称")
    parser.add_argument("--base_url", type=str, default=None, help="可选：自定义 OpenAI 兼容接口地址")
    parser.add_argument("--shots", type=int, default=2, help="Few-shot 示例文档篇数 (推荐 2)")
    parser.add_argument("--verify_gold", action="store_true", help="免API自检模式：验证金标准导出得分为 100.0 F1")
    args = parser.parse_args()

    dev_docs = load_jsonlines(args.dev_jsonlines)
    test_docs = load_jsonlines(args.test_jsonlines)

    # 选取节点数适中且包含共指链的前 k 篇 dev 文档作为固定 few-shot 示例
    dev_candidates = [d for d in dev_docs if len(d.get(FIELD_MAP["clusters"], [])) > 0]
    dev_candidates.sort(key=lambda d: sum(len(s) for s in d[FIELD_MAP["sentences"]]))
    few_shot_docs = dev_candidates[: args.shots]

    pred_clusters_per_doc: Dict[str, List[List[int]]] = {}
    latencies_ms: List[float] = []
    total_hallucinations = 0

    if args.verify_gold:
        print("[Verify Mode] Exporting gold clusters directly without calling API...")
        for doc in test_docs:
            dkey = doc[FIELD_MAP["doc_key"]]
            pred_clusters_per_doc[dkey] = normalize_gold_clusters(doc[FIELD_MAP["clusters"]])
    else:
        client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=args.base_url,
        )
        for idx, doc in enumerate(test_docs, 1):
            dkey = doc[FIELD_MAP["doc_key"]]
            messages, total_nodes = build_messages(doc, few_shot_docs)

            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw_content = resp.choices[0].message.content or "{}"
            clusters, hall_cnt = parse_and_clean_clusters(raw_content, total_nodes)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            pred_clusters_per_doc[dkey] = clusters
            latencies_ms.append(elapsed_ms)
            total_hallucinations += hall_cnt
            print(
                f"[{idx}/{len(test_docs)}] {dkey}: {total_nodes} nodes -> "
                f"{len(clusters)} clusters | {elapsed_ms:.1f} ms | "
                f"invalid IDs dropped: {hall_cnt}"
            )

    gold_file = export_conll_files(
        test_docs,
        pred_clusters_per_doc,
        out_pred_path=args.out_pred,
        existing_gold_conll=args.gold_conll,
    )

    if os.path.exists(args.scorer_path):
        scores = run_conll_scorer(args.scorer_path, gold_file, args.out_pred)
        print("\n" + "=" * 65)
        print(
            f"CoNLL Results -> MUC: {scores['muc']:.1f} | "
            f"B3: {scores['bcub']:.1f} | CEAF_phi4: {scores['ceafe']:.1f} | "
            f"Avg F1: {scores['avg']:.1f}"
        )
        if latencies_ms:
            avg_lat = sum(latencies_ms) / len(latencies_ms)
            print(f"Average Inference Latency: {avg_lat:.0f} ms/doc (Hallucinated IDs dropped: {total_hallucinations})")
        print("=" * 65)
    else:
        print(f"Saved predictions to {args.out_pred}. Run perl scorer.pl to get scores.")


if __name__ == "__main__":
    main()