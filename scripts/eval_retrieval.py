from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config.settings import get_settings
from src.catalog.candidate_pool import shape_candidate_pool, flatten_candidate_pool
from src.catalog.compatibility import build_compatibility_layer
from src.catalog.pruning import build_shortlist
from src.catalog.assembly import assemble_capsule
from src.catalog.wardrobe_result import build_wardrobe_result, replace_wardrobe_item
from src.catalog.roles import build_role_distribution
from src.catalog.scoring import FX_TO_RUB
from src.embeddings.batch_embed_refs import batch_embed_reference_images
from src.index.retrieve import run_retrieval
from src.index.search_faiss import load_index_and_map, search_index
from src.storage.sqlite_store import connect_sqlite, get_catalog_item_map


def _load_cases(cases_path: Path) -> list[dict]:
    if cases_path.is_dir():
        cases: list[dict] = []
        for file_path in sorted(cases_path.glob("*.json")):
            cases.append(json.loads(file_path.read_text(encoding="utf-8")))
        return cases
    return json.loads(cases_path.read_text(encoding="utf-8"))


def _compute_precision(results: list[dict], labels: dict[str, str], cutoff: int) -> float | None:
    if not labels:
        return None
    subset = results[:cutoff]
    if not subset:
        return None
    relevant = sum(1 for item in subset if labels.get(item["itemId"]) == "relevant")
    return round(relevant / len(subset), 4)


def _compute_boolean_label_rate(results: list[dict], label_payload: dict[str, dict], field: str, cutoff: int) -> float | None:
    if not label_payload:
        return None
    subset = results[:cutoff]
    labeled_subset = [item for item in subset if item["itemId"] in label_payload]
    if not labeled_subset:
        return None
    positives = sum(1 for item in labeled_subset if bool(label_payload[item["itemId"]].get(field)))
    return round(positives / len(labeled_subset), 4)


def _read_case_labels(labels_dir: Path | None, case_id: str) -> tuple[dict[str, str], dict[str, dict], dict[str, dict]]:
    if labels_dir is None:
        return {}, {}, {}
    label_file = labels_dir / f"{case_id}.json"
    if not label_file.exists():
        return {}, {}, {}
    payload = json.loads(label_file.read_text(encoding="utf-8"))
    label_map = {
        str(entry["itemId"]): str(entry.get("label", ""))
        for entry in payload.get("labels", [])
    }
    detailed_map = {str(entry["itemId"]): entry for entry in payload.get("labels", [])}
    pair_label_map = {
        f"{entry['itemAId']}::{entry['itemBId']}": entry
        for entry in payload.get("pairLabels", [])
    }
    return label_map, detailed_map, pair_label_map


def _compute_role_coverage(results: list[dict]) -> dict[str, int]:
    return build_role_distribution(results)


def _has_capsule_coverage(role_distribution: dict[str, int]) -> bool:
    return (
        role_distribution.get("top", 0) >= 2
        and role_distribution.get("bottom", 0) >= 2
        and role_distribution.get("shoes", 0) >= 1
    )


def _compute_archetype_distribution(results: list[dict]) -> dict[str, int]:
    distribution = {key: 0 for key in ("anchor", "supporting", "statement", "filler")}
    for result in results:
        archetype = str(result.get("archetype") or "")
        if archetype in distribution:
            distribution[archetype] += 1
    return distribution


def _average_capsule_fit_by_role(results: list[dict]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for result in results:
        role = str(result.get("normalizedRole") or "other")
        grouped.setdefault(role, []).append(float(result.get("capsuleFitScore") or 0.0))
    return {role: round(sum(values) / len(values), 4) for role, values in grouped.items() if values}


def _budget_pressure(results: list[dict], budget: float | None, currency: str | None = None) -> dict[str, float | bool]:
    if not budget or budget <= 0:
        return {"averagePrice": round(sum(float(r.get("price") or 0.0) for r in results) / max(len(results), 1), 2), "highPriceShare": 0.0, "budgetAware": False}
    normalized_budget = budget * FX_TO_RUB.get((currency or "RUB").upper(), 1.0)
    average_price = sum(float(r.get("price") or 0.0) for r in results) / max(len(results), 1)
    high_price_share = sum(1 for r in results if float(r.get("price") or 0.0) > normalized_budget * 0.25) / max(len(results), 1)
    return {
        "averagePrice": round(average_price, 2),
        "highPriceShare": round(high_price_share, 4),
        "budgetAware": high_price_share < 0.35,
    }


def _compute_pair_label_rate(edges: list[dict], pair_labels: dict[str, dict], cutoff: int, field: str) -> float | None:
    subset = edges[:cutoff]
    labeled_subset = []
    for edge in subset:
        key = f"{edge['itemAId']}::{edge['itemBId']}"
        reverse_key = f"{edge['itemBId']}::{edge['itemAId']}"
        label = pair_labels.get(key) or pair_labels.get(reverse_key)
        if label is not None:
            labeled_subset.append(label)
    if not labeled_subset:
        return None
    positives = sum(1 for label in labeled_subset if label.get(field))
    return round(positives / len(labeled_subset), 4)


def _resolve_reference_paths(settings, selected_images: list[str]) -> list[Path]:
    return [settings.app_reference_images_dir / file_name for file_name in selected_images]


def main() -> int:
    settings = get_settings()
    cases_path = Path(sys.argv[sys.argv.index("--cases") + 1]) if "--cases" in sys.argv else ROOT / "data" / "retrieval_eval_sets.json"
    labels_dir = Path(sys.argv[sys.argv.index("--labels-dir") + 1]) if "--labels-dir" in sys.argv else None

    output_dir = settings.output_dir / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    index, id_map = load_index_and_map(settings.faiss_index_path, settings.id_map_path)
    connection = connect_sqlite(settings.sqlite_path)
    item_map = get_catalog_item_map(connection)
    connection.close()

    cases = _load_cases(cases_path)
    summary_cases: list[dict] = []

    for case in cases:
      case_id = str(case["id"])
      top_k = int(case.get("topK", 20))
      selected_images = list(case["selectedImages"])
      budget = float(case.get("budget", 0) or 0)
      currency = case.get("currency")

      raw_query_vector, valid_paths = batch_embed_reference_images(
          _resolve_reference_paths(settings, selected_images),
          model_name=settings.embedding_model,
          device=settings.embedding_device,
      )
      if raw_query_vector is None:
          raise RuntimeError(f"Could not build query vector for {case_id}")

      raw_scores, raw_indices = search_index(index, raw_query_vector, min(max(top_k * 5, 100), len(id_map)))
      raw_results: list[dict] = []
      for score, idx in zip(raw_scores[0], raw_indices[0], strict=True):
          if idx < 0 or idx >= len(id_map):
              continue
          item_id = str(id_map[idx]["item_id"])
          item = item_map.get(item_id)
          if not item:
              continue
          raw_results.append(
              {
                  "itemId": item_id,
                  "title": item["title"],
                  "brand": item.get("brand"),
                  "category": item.get("category"),
                  "score": round(float(score), 4),
              }
          )

      results, stats, valid_count = run_retrieval(
          selected_images=selected_images,
          top_k=top_k,
          budget=budget,
          budget_currency=currency,
          reference_dir=settings.app_reference_images_dir,
          embedding_model=settings.embedding_model,
          embedding_device=settings.embedding_device,
          index=index,
          id_map=id_map,
          item_map=item_map,
          near_duplicate_threshold=settings.near_duplicate_threshold,
      )

      labels, detailed_labels, pair_labels = _read_case_labels(labels_dir, case_id)
      role_coverage = _compute_role_coverage(results)
      archetype_distribution = _compute_archetype_distribution(results)
      average_capsule_fit = _average_capsule_fit_by_role(results)
      budget_pressure = _budget_pressure(results, budget, currency)
      pool, _pool_debug = shape_candidate_pool(
          results,
          budget=budget,
          budget_currency=currency,
      )
      compatibility_edges, compatibility_summary, reusable_core = build_compatibility_layer(
          flatten_candidate_pool(pool),
          budget=budget,
          currency=currency,
      )
      shortlist, shortlist_summary, shortlist_feasibility = build_shortlist(
          pool,
          compatibility_edges,
          reusable_core,
          budget=budget,
          currency=currency,
      )
      shortlist_items = flatten_candidate_pool(shortlist)
      shortlist_compatibility_edges, shortlist_compatibility_summary, shortlist_reusable_core = build_compatibility_layer(
          shortlist_items,
          budget=budget,
          currency=currency,
      )
      assembly = assemble_capsule(
          shortlist,
          shortlist_compatibility_edges,
          budget=budget,
          currency=currency,
      )
      wardrobe_result = build_wardrobe_result(
          grouped_items=shortlist,
          assembly=assembly,
          budget=budget,
          currency=currency,
      )
      replace_probe = None
      if wardrobe_result.get("items"):
          removal_candidate = max(
              wardrobe_result["items"],
              key=lambda item: (int(item.get("lookCount", 0)), str(item.get("itemId"))),
          )
          replaced_result, replaced_assembly = replace_wardrobe_item(
              pool=pool,
              shortlist=shortlist,
              current_item_ids=[str(item["itemId"]) for item in wardrobe_result["items"]],
              remove_item_id=str(removal_candidate["itemId"]),
              budget=budget,
              currency=currency,
          )
          original_ids = {str(item["itemId"]) for item in wardrobe_result["items"]}
          replaced_ids = {str(item["itemId"]) for item in replaced_result["items"]}
          preserved_ids = (original_ids - {str(removal_candidate["itemId"])}) & replaced_ids
          replace_probe = {
              "removedItemId": removal_candidate["itemId"],
              "preservedItemCount": len(preserved_ids),
              "itemChangeCount": len((original_ids | replaced_ids) - preserved_ids),
              "budgetFit": replaced_result["budgetSummary"]["budgetFit"],
              "lookCount": replaced_result["userFacingSummary"]["lookCount"],
              "selectionMethod": replaced_assembly.get("selectionMethod"),
          }
      report = {
          "caseId": case_id,
          "selectedImages": selected_images,
          "query": {
              "selectedCount": valid_count,
              "topK": top_k,
              "budget": budget,
              "currency": currency,
          },
          "dedupeStats": {
              "rawTopKCount": stats.raw_top_k_count,
              "removedExactDuplicates": stats.removed_exact_duplicates,
              "removedNearDuplicates": stats.removed_near_duplicates,
              "removedByBrandCap": stats.removed_by_brand_cap,
              "removedByCategoryCap": stats.removed_by_category_cap,
              "finalReturnedCount": stats.final_returned_count,
          },
          "roleCoverage": role_coverage,
          "archetypeDistribution": archetype_distribution,
          "averageCapsuleFitScoreByRole": average_capsule_fit,
          "budgetPressure": budget_pressure,
          "hasCapsuleCoverage": _has_capsule_coverage(role_coverage),
          "usableForCompactWardrobe": _has_capsule_coverage(role_coverage) and archetype_distribution.get("anchor", 0) >= 2 and bool(budget_pressure.get("budgetAware")),
          "compatibilitySummary": compatibility_summary,
          "reusableCore": reusable_core,
          "compatibilityEdges": compatibility_edges,
          "shortlist": shortlist,
          "shortlistSummary": shortlist_summary,
          "shortlistFeasibility": shortlist_feasibility,
          "assembly": assembly,
          "wardrobeResult": wardrobe_result,
          "assemblyComparison": {
              "selectionMethod": assembly.get("selectionMethod"),
              "capsuleScore": assembly.get("capsuleScore", 0.0),
              "greedyBaselineCapsuleScore": (assembly.get("baseline") or {}).get("capsuleScore", 0.0),
              "improvedVsGreedy": bool(
                  float(assembly.get("capsuleScore", 0.0))
                  > float((assembly.get("baseline") or {}).get("capsuleScore", 0.0))
              ),
          },
          "replaceProbe": replace_probe,
          "beforeRerank": raw_results[:20],
          "results": [
              {
                  "itemId": row["itemId"],
                  "title": row["title"],
                  "brand": row.get("brand"),
                  "category": row.get("category"),
                  "normalizedRole": row.get("normalizedRole"),
                  "archetype": row.get("archetype"),
                  "score": round(float(row["score"]), 4),
                  "relevanceScore": row.get("relevanceScore"),
                  "versatilityScore": row.get("versatilityScore"),
                  "roleUtilityScore": row.get("roleUtilityScore"),
                  "priceFitScore": row.get("priceFitScore"),
                  "duplicationPenalty": row.get("duplicationPenalty"),
                  "capsuleFitScore": row.get("capsuleFitScore"),
                  "productUrl": row.get("productUrl"),
              }
              for row in results
          ],
          "labels": detailed_labels,
          "pairLabels": pair_labels,
      }
      (output_dir / f"{case_id}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

      top20 = results[:20]
      top20_role_coverage = _compute_role_coverage(top20)
      top20_archetypes = _compute_archetype_distribution(top20)
      top20_pool, _top20_pool_debug = shape_candidate_pool(
          top20,
          budget=budget,
          budget_currency=currency,
      )
      top20_edges, top20_compatibility, top20_reusable_core = build_compatibility_layer(
          flatten_candidate_pool(top20_pool),
          budget=budget,
          currency=currency,
      )
      top20_shortlist, top20_shortlist_summary, top20_shortlist_feasibility = build_shortlist(
          top20_pool,
          top20_edges,
          top20_reusable_core,
          budget=budget,
          currency=currency,
      )
      top20_shortlist_items = flatten_candidate_pool(top20_shortlist)
      shortlist_compatibility_edges, shortlist_compatibility_summary, shortlist_reusable_core = build_compatibility_layer(
          top20_shortlist_items,
          budget=budget,
          currency=currency,
      )
      top20_assembly = assemble_capsule(
          top20_shortlist,
          shortlist_compatibility_edges,
          budget=budget,
          currency=currency,
      )
      top20_wardrobe_result = build_wardrobe_result(
          grouped_items=top20_shortlist,
          assembly=top20_assembly,
          budget=budget,
          currency=currency,
      )
      top20_replace_probe = None
      if top20_wardrobe_result.get("items"):
          removal_candidate = max(
              top20_wardrobe_result["items"],
              key=lambda item: (int(item.get("lookCount", 0)), str(item.get("itemId"))),
          )
          replaced_result, replaced_assembly = replace_wardrobe_item(
              pool=top20_pool,
              shortlist=top20_shortlist,
              current_item_ids=[str(item["itemId"]) for item in top20_wardrobe_result["items"]],
              remove_item_id=str(removal_candidate["itemId"]),
              budget=budget,
              currency=currency,
          )
          original_ids = {str(item["itemId"]) for item in top20_wardrobe_result["items"]}
          replaced_ids = {str(item["itemId"]) for item in replaced_result["items"]}
          preserved_ids = (original_ids - {str(removal_candidate["itemId"])}) & replaced_ids
          top20_replace_probe = {
              "removedItemId": removal_candidate["itemId"],
              "preservedItemCount": len(preserved_ids),
              "itemChangeCount": len((original_ids | replaced_ids) - preserved_ids),
              "budgetFit": replaced_result["budgetSummary"]["budgetFit"],
              "lookCount": replaced_result["userFacingSummary"]["lookCount"],
              "selectionMethod": replaced_assembly.get("selectionMethod"),
          }
      summary_cases.append(
          {
              "caseId": case_id,
              "selectedCount": valid_count,
              "returnedCount": len(results),
              "rawReturnedCount": len(raw_results[:20]),
              "precisionAt10": _compute_precision(results, labels, 10),
              "precisionAt20": _compute_precision(results, labels, 20),
              "rawUniqueBrandsTop20": len({row.get("brand") for row in raw_results[:20] if row.get("brand")}),
              "rawUniqueCategoriesTop20": len({row.get("category") for row in raw_results[:20] if row.get("category")}),
              "uniqueBrandsTop20": len({row.get("brand") for row in top20 if row.get("brand")}),
              "uniqueCategoriesTop20": len({row.get("category") for row in top20 if row.get("category")}),
              "roleCoverageTop20": top20_role_coverage,
              "archetypeDistributionTop20": top20_archetypes,
              "averageCapsuleFitScoreByRole": _average_capsule_fit_by_role(top20),
              "budgetPressure": _budget_pressure(top20, budget, currency),
              "hasCapsuleCoverage": _has_capsule_coverage(top20_role_coverage),
              "usableForCompactWardrobe": _has_capsule_coverage(top20_role_coverage) and top20_archetypes.get("anchor", 0) >= 2,
              "anchorCount": top20_archetypes.get("anchor", 0),
              "statementCount": top20_archetypes.get("statement", 0),
              "compatibility": top20_compatibility,
              "reusableCoreCount": len(top20_reusable_core.get("items", [])),
              "reusableCoreLabels": top20_reusable_core.get("labelCounts", {}),
              "canSupportCompactLooks": bool(top20_compatibility.get("looksFeasible")) and len(top20_reusable_core.get("items", [])) >= 2,
              "shortlist": {
                  "sizeAfter": len(top20_shortlist_items),
                  "roleCoverageAfter": build_role_distribution(top20_shortlist_items),
                  "reusableItemDensityAfter": top20_shortlist_summary.get("reusableItemDensityAfter"),
                  "compatibilityDensityAfter": round(
                      shortlist_compatibility_summary.get("strongPairCount", 0) / max(len(top20_shortlist_items), 1),
                      4,
                  )
                  if top20_shortlist_items
                  else 0.0,
                  "budgetPressureAfter": _budget_pressure(top20_shortlist_items, budget, currency),
                  "feasibility": top20_shortlist_feasibility,
                  "improvedCompactWardrobeReadiness": bool(top20_shortlist_feasibility.get("feasibleLookCountEstimate", 0) >= 2)
                  and (
                      top20_shortlist_summary.get("reusableItemDensityAfter", 0.0)
                      >= top20_shortlist_summary.get("reusableItemDensityBefore", 0.0)
                  ),
                  "compatibilityAfter": shortlist_compatibility_summary,
                  "reusableCoreCountAfter": len(shortlist_reusable_core.get("items", [])),
              },
              "assembly": {
                  "lookCount": top20_assembly.get("summary", {}).get("lookCount", 0),
                  "averageLookScore": top20_assembly.get("summary", {}).get("averageLookScore", 0.0),
                  "reuseRatio": top20_assembly.get("summary", {}).get("reuseRatio", 0.0),
                  "totalItems": top20_assembly.get("summary", {}).get("totalItems", 0),
                  "budgetFit": top20_assembly.get("summary", {}).get("budgetFit", False),
                  "structurallyValid": top20_assembly.get("summary", {}).get("structurallyValid", False),
                  "lookDiversity": top20_assembly.get("summary", {}).get("lookDiversity", 0.0),
                  "compactnessScore": top20_assembly.get("summary", {}).get("capsuleCompactness", 0.0),
                  "capsuleScore": top20_assembly.get("capsuleScore", 0.0),
                  "overreusePenalty": top20_assembly.get("metrics", {}).get("overreusePenalty", 0.0),
                  "duplicateLookPenalty": top20_assembly.get("metrics", {}).get("duplicateLookPenalty", 0.0),
                  "selectionMethod": top20_assembly.get("selectionMethod"),
                    "greedyBaselineCapsuleScore": (top20_assembly.get("baseline") or {}).get("capsuleScore", 0.0),
                    "improvedVsGreedy": bool(
                        float(top20_assembly.get("capsuleScore", 0.0))
                        > float((top20_assembly.get("baseline") or {}).get("capsuleScore", 0.0))
                    ),
              },
              "wardrobeResult": {
                  "valid": bool(top20_wardrobe_result["userFacingSummary"]["lookCount"] >= 2 and top20_wardrobe_result["userFacingSummary"]["itemCount"] >= 4),
                  "finalItemCount": top20_wardrobe_result["userFacingSummary"]["itemCount"],
                  "finalTotalCost": top20_wardrobe_result["budgetSummary"]["totalCost"],
                  "averageItemReuse": round(
                      sum(int(item["lookCount"]) for item in top20_wardrobe_result["items"]) / max(len(top20_wardrobe_result["items"]), 1),
                      4,
                  ),
                  "replaceItemStability": top20_replace_probe,
                  "preservesBudgetAndLookCount": bool(
                      top20_replace_probe
                      and top20_replace_probe["budgetFit"]
                      and top20_replace_probe["lookCount"] >= top20_wardrobe_result["userFacingSummary"]["lookCount"] - 1
                  ),
              },
              "wearableRateAt20": _compute_boolean_label_rate(top20, detailed_labels, "wearable", 20),
              "versatileRateAt20": _compute_boolean_label_rate(top20, detailed_labels, "versatile", 20),
              "capsuleRateAt20": _compute_boolean_label_rate(top20, detailed_labels, "can_fit_capsule", 20),
              "budgetAppropriateRateAt20": _compute_boolean_label_rate(top20, detailed_labels, "budget_appropriate", 20),
              "pairCompatibleRateAt10": _compute_pair_label_rate(top20_edges, pair_labels, 10, "compatible"),
              "pairBorderlineRateAt10": _compute_pair_label_rate(top20_edges, pair_labels, 10, "borderline"),
              "topBrands": Counter(row.get("brand") or "" for row in top20).most_common(5),
              "topCategories": Counter(row.get("category") or "" for row in top20).most_common(5),
          }
      )

    summary = {
        "cases": summary_cases,
        "totalCases": len(summary_cases),
        "embeddingModel": settings.embedding_model,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
