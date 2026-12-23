#!/usr/bin/env node
/**
 * Cross-Runtime Numerical & Ranking Parity Verification Harness
 * Reference implementation for rag-rerank-bench (Apache-2.0).
 *
 * Computes:
 *  - Max absolute score drift & MAE between baseline and candidate runtimes
 *  - NDCG@10 and MRR@10 deltas against TREC/MS MARCO qrels
 *  - Kendall's tau rank correlation & Top-K set overlap
 */

import fs from 'node:fs';

function parseArgs(argv) {
  const args = {
    maxAbsTol: 1e-4,
    ndcgDropTol: 0.002,
    mrrDropTol: 0.002,
    minTau: 0.98,
    minOverlap: 0.95,
    k: 10,
  };
  for (let i = 2; i < argv.length; i++) {
    const flag = argv[i];
    const val = argv[i + 1];
    if (flag === '--baseline') { args.baseline = val; i++; }
    else if (flag === '--candidate') { args.candidate = val; i++; }
    else if (flag === '--qrels') { args.qrels = val; i++; }
    else if (flag === '--max-abs-tol') { args.maxAbsTol = Number(val); i++; }
    else if (flag === '--ndcg-drop-tol') { args.ndcgDropTol = Number(val); i++; }
    else if (flag === '--mrr-drop-tol') { args.mrrDropTol = Number(val); i++; }
    else if (flag === '--min-tau') { args.minTau = Number(val); i++; }
    else if (flag === '--min-overlap') { args.minOverlap = Number(val); i++; }
    else if (flag === '--k') { args.k = Number(val); i++; }
  }
  if (!args.baseline || !args.candidate || !args.qrels) {
    console.error('Usage: node verify_parity.mjs --baseline <file> --candidate <file> --qrels <file>');
    process.exit(2);
  }
  return args;
}

function rankDocs(scoreMap) {
  return Object.entries(scoreMap)
    .sort((a, b) => (b[1] - a[1]) || a[0].localeCompare(b[0]))
    .map(([docId]) => docId);
}

function dcgAtK(ranked, relMap, k) {
  let dcg = 0;
  for (let i = 0; i < Math.min(k, ranked.length); i++) {
    const rel = relMap[ranked[i]] || 0;
    if (rel > 0) dcg += (Math.pow(2, rel) - 1) / Math.log2(i + 2);
  }
  return dcg;
}

function ndcgAtK(ranked, relMap, k) {
  const ideal = Object.values(relMap).filter(r => r > 0).sort((a, b) => b - a);
  if (ideal.length === 0) return 1.0;
  let idcg = 0;
  for (let i = 0; i < Math.min(k, ideal.length); i++) {
    idcg += (Math.pow(2, ideal[i]) - 1) / Math.log2(i + 2);
  }
  return idcg === 0 ? 0 : dcgAtK(ranked, relMap, k) / idcg;
}

function mrrAtK(ranked, relMap, k) {
  for (let i = 0; i < Math.min(k, ranked.length); i++) {
    if ((relMap[ranked[i]] || 0) > 0) return 1 / (i + 1);
  }
  return 0;
}

function kendallTau(rankA, rankB) {
  const posB = new Map(rankB.map((d, idx) => [d, idx]));
  const common = rankA.filter(d => posB.has(d));
  const n = common.length;
  if (n < 2) return 1.0;
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (posB.get(common[i]) < posB.get(common[j])) concordant++;
      else discordant++;
    }
  }
  return (concordant - discordant) / ((n * (n - 1)) / 2);
}

function topKOverlap(rankA, rankB, k) {
  const topA = new Set(rankA.slice(0, k));
  const topB = rankB.slice(0, k);
  const denom = Math.max(1, Math.min(k, topA.size, topB.length));
  let hits = 0;
  for (const d of topB) if (topA.has(d)) hits++;
  return hits / denom;
}

function main() {
  const args = parseArgs(process.argv);
  const baseline = JSON.parse(fs.readFileSync(args.baseline, 'utf8'));
  const candidate = JSON.parse(fs.readFileSync(args.candidate, 'utf8'));
  const qrels = JSON.parse(fs.readFileSync(args.qrels, 'utf8'));

  const qids = Object.keys(baseline);
  let maxAbsDiff = 0;
  let sumAbsDiff = 0;
  let totalPairs = 0;
  let baseNdcgSum = 0;
  let candNdcgSum = 0;
  let baseMrrSum = 0;
  let candMrrSum = 0;
  let tauSum = 0;
  let overlapSum = 0;

  for (const qid of qids) {
    const bScores = baseline[qid] || {};
    const cScores = candidate[qid] || {};
    const rels = qrels[qid] || {};

    for (const [docId, bVal] of Object.entries(bScores)) {
      if (!(docId in cScores)) {
        console.error(`Missing doc ${docId} for query ${qid} in candidate scores.`);
        process.exit(1);
      }
      const diff = Math.abs(bVal - cScores[docId]);
      if (diff > maxAbsDiff) maxAbsDiff = diff;
      sumAbsDiff += diff;
      totalPairs++;
    }

    const rankB = rankDocs(bScores);
    const rankC = rankDocs(cScores);
    baseNdcgSum += ndcgAtK(rankB, rels, args.k);
    candNdcgSum += ndcgAtK(rankC, rels, args.k);
    baseMrrSum += mrrAtK(rankB, rels, args.k);
    candMrrSum += mrrAtK(rankC, rels, args.k);
    tauSum += kendallTau(rankB, rankC);
    overlapSum += topKOverlap(rankB, rankC, args.k);
  }

  const n = Math.max(1, qids.length);
  const report = {
    queries: qids.length,
    scored_pairs: totalPairs,
    max_abs_diff: Number(maxAbsDiff.toExponential(4)),
    mae: Number((sumAbsDiff / Math.max(1, totalPairs)).toExponential(4)),
    baseline_ndcg_at_k: Number((baseNdcgSum / n).toFixed(4)),
    candidate_ndcg_at_k: Number((candNdcgSum / n).toFixed(4)),
    ndcg_delta: Number(((candNdcgSum - baseNdcgSum) / n).toFixed(4)),
    baseline_mrr_at_k: Number((baseMrrSum / n).toFixed(4)),
    candidate_mrr_at_k: Number((candMrrSum / n).toFixed(4)),
    mrr_delta: Number(((candMrrSum - baseMrrSum) / n).toFixed(4)),
    mean_kendall_tau: Number((tauSum / n).toFixed(4)),
    mean_topk_overlap: Number((overlapSum / n).toFixed(4)),
  };

  const failures = [];
  if (maxAbsDiff > args.maxAbsTol) failures.push(`max_abs_diff ${maxAbsDiff} > ${args.maxAbsTol}`);
  if (report.ndcg_delta < -args.ndcgDropTol) failures.push(`ndcg_delta ${report.ndcg_delta} < -${args.ndcgDropTol}`);
  if (report.mrr_delta < -args.mrrDropTol) failures.push(`mrr_delta ${report.mrr_delta} < -${args.mrrDropTol}`);
  if (report.mean_kendall_tau < args.minTau) failures.push(`kendall_tau ${report.mean_kendall_tau} < ${args.minTau}`);
  if (report.mean_topk_overlap < args.minOverlap) failures.push(`topk_overlap ${report.mean_topk_overlap} < ${args.minOverlap}`);

  console.log(JSON.stringify({ status: failures.length === 0 ? 'PASS' : 'FAIL', report, failures }, null, 2));
  process.exit(failures.length === 0 ? 0 : 1);
}

main();
