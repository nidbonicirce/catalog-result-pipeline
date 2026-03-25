from __future__ import annotations

from functools import lru_cache
import json
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    CandidatePoolRequest,
    CandidatePoolResponse,
    ReplaceWardrobeItemRequest,
    RetrievalRequest,
    RetrievalResponse,
    WardrobeResultRequest,
    WardrobeResultResponse,
)
from src.catalog.candidate_pool import attach_normalized_roles, flatten_candidate_pool, shape_candidate_pool
from src.catalog.compatibility import build_compatibility_layer
from src.catalog.pruning import build_shortlist
from src.catalog.assembly import assemble_capsule
from src.catalog.wardrobe_result import build_wardrobe_result, replace_wardrobe_item
from src.config.settings import get_settings
from src.index.retrieve import run_retrieval
from src.index.search_faiss import load_index_and_map
from src.storage.sqlite_store import connect_sqlite, get_catalog_item_map

logger = logging.getLogger("retrieval_api")


@lru_cache(maxsize=1)
def _load_runtime():
    settings = get_settings()
    index, id_map = load_index_and_map(settings.faiss_index_path, settings.id_map_path)
    connection = connect_sqlite(settings.sqlite_path)
    item_map = get_catalog_item_map(connection)
    build_meta = None
    if settings.build_meta_path.exists():
        build_meta = json.loads(settings.build_meta_path.read_text(encoding="utf-8"))
    return settings, index, id_map, item_map, build_meta


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Wardrobe Retrieval API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allow_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def validate_startup() -> None:
        validation = settings.assert_runtime_ready()
        logger.info(
            "retrieval-api startup ready host=%s port=%s cors_origins=%s artifacts_found=%s/%s",
            settings.api_host,
            settings.api_port,
            len(settings.cors_allow_origins),
            validation.artifacts_found,
            validation.artifacts_total,
        )

    @app.get("/health")
    def health() -> dict[str, str | bool]:
        return {"ok": True, "service": "retrieval-api"}

    @app.get("/api/health")
    def health_api() -> dict[str, str | bool]:
        return {"ok": True, "service": "retrieval-api"}

    def _run_core_pipeline(
        selected_images: list[str],
        *,
        budget: float | None,
        currency: str | None,
        pool_limits: dict[str, int] | None = None,
    ):
        settings, index, id_map, item_map, build_meta = _load_runtime()
        resolved_limits = pool_limits or {
            "top": 20,
            "bottom": 20,
            "shoes": 12,
            "outerwear": 10,
            "accessory": 8,
            "other": 8,
        }

        results, stats, valid_count = run_retrieval(
            selected_images=selected_images,
            top_k=sum(resolved_limits.values()),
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
        results_with_roles = attach_normalized_roles(results)
        pool, pool_debug = shape_candidate_pool(
            results_with_roles,
            resolved_limits,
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
        shortlist_edges, shortlist_compatibility_summary, shortlist_reusable_core = build_compatibility_layer(
            flatten_candidate_pool(shortlist),
            budget=budget,
            currency=currency,
        )
        assembly = assemble_capsule(
            shortlist,
            shortlist_edges,
            budget=budget,
            currency=currency,
        )
        return {
            "settings": settings,
            "build_meta": build_meta,
            "results": results,
            "stats": stats,
            "valid_count": valid_count,
            "pool": pool,
            "pool_debug": pool_debug,
            "compatibility_edges": compatibility_edges,
            "compatibility_summary": compatibility_summary,
            "reusable_core": reusable_core,
            "shortlist": shortlist,
            "shortlist_summary": shortlist_summary,
            "shortlist_feasibility": shortlist_feasibility,
            "shortlist_edges": shortlist_edges,
            "shortlist_compatibility_summary": shortlist_compatibility_summary,
            "shortlist_reusable_core": shortlist_reusable_core,
            "assembly": assembly,
        }

    @app.post("/api/retrieval/by-taste", response_model=RetrievalResponse)
    def retrieval_by_taste(payload: RetrievalRequest) -> RetrievalResponse:
        settings, index, id_map, item_map, build_meta = _load_runtime()

        try:
            filtered_rows, stats, valid_count = run_retrieval(
                selected_images=payload.selectedImages,
                top_k=payload.topK,
                budget=None,
                budget_currency=None,
                reference_dir=settings.app_reference_images_dir,
                embedding_model=settings.embedding_model,
                embedding_device=settings.embedding_device,
                index=index,
                id_map=id_map,
                item_map=item_map,
                near_duplicate_threshold=settings.near_duplicate_threshold,
            )
        except FileNotFoundError as error:
            raise HTTPException(status_code=400, detail=f"Reference image not found: {error}") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        return RetrievalResponse(
            query={
                "selectedCount": valid_count,
                "topK": payload.topK,
            },
            results=[
                {
                    "itemId": row["itemId"],
                    "title": row["title"],
                    "brand": row.get("brand"),
                    "category": row.get("category"),
                    "normalizedRole": row.get("normalizedRole"),
                    "archetype": row.get("archetype"),
                    "price": row.get("price"),
                    "currency": row.get("currency"),
                    "imageUrl": row["imageUrl"],
                    "productUrl": row.get("productUrl"),
                    "source": row.get("source"),
                    "score": round(float(row["score"]), 4),
                    "relevanceScore": row.get("relevanceScore"),
                    "versatilityScore": row.get("versatilityScore"),
                    "roleUtilityScore": row.get("roleUtilityScore"),
                    "priceFitScore": row.get("priceFitScore"),
                    "duplicationPenalty": row.get("duplicationPenalty"),
                    "capsuleFitScore": row.get("capsuleFitScore"),
                }
                for row in filtered_rows
            ],
            debug=(
                {
                    "selectedImageIds": payload.selectedImages,
                    "rawTopKCount": stats.raw_top_k_count,
                    "removedExactDuplicates": stats.removed_exact_duplicates,
                    "removedNearDuplicates": stats.removed_near_duplicates,
                    "removedByBrandCap": stats.removed_by_brand_cap,
                    "removedByCategoryCap": stats.removed_by_category_cap,
                    "finalReturnedCount": stats.final_returned_count,
                    "embeddingModel": settings.embedding_model,
                    "faissIndexMeta": build_meta,
                }
                if payload.debug
                else None
            ),
        )

    @app.post("/api/retrieval/candidate-pool", response_model=CandidatePoolResponse)
    def retrieval_candidate_pool(payload: CandidatePoolRequest) -> CandidatePoolResponse:
        try:
            runtime = _run_core_pipeline(
                payload.selectedImages,
                budget=payload.budget,
                currency=payload.currency,
                pool_limits=payload.limits.model_dump(),
            )
        except FileNotFoundError as error:
            raise HTTPException(status_code=400, detail=f"Reference image not found: {error}") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        valid_count = runtime["valid_count"]
        pool = runtime["pool"]
        pool_debug = runtime["pool_debug"]
        compatibility_edges = None
        compatibility_summary = None
        reusable_core = None
        shortlist = None
        shortlist_summary = None
        shortlist_feasibility = None
        assembly = None
        if payload.includeCompatibility or payload.includeShortlist:
            compatibility_edges = runtime["compatibility_edges"]
            compatibility_summary = runtime["compatibility_summary"]
            reusable_core = runtime["reusable_core"]
        if payload.includeShortlist:
            shortlist = runtime["shortlist"]
            shortlist_summary = runtime["shortlist_summary"]
            shortlist_feasibility = runtime["shortlist_feasibility"]
        if payload.includeAssembly:
            assembly = runtime["assembly"]

        return CandidatePoolResponse(
            query={
                "selectedCount": valid_count,
                "budget": payload.budget,
                "currency": payload.currency,
            },
            pool={
                role: [
                    {
                        "itemId": row["itemId"],
                        "title": row["title"],
                        "brand": row.get("brand"),
                        "category": row.get("category"),
                        "normalizedRole": row.get("normalizedRole"),
                        "archetype": row.get("archetype"),
                        "price": row.get("price"),
                        "currency": row.get("currency"),
                        "imageUrl": row["imageUrl"],
                        "productUrl": row.get("productUrl"),
                        "source": row.get("source"),
                        "score": round(float(row["score"]), 4),
                        "relevanceScore": row.get("relevanceScore"),
                        "versatilityScore": row.get("versatilityScore"),
                        "roleUtilityScore": row.get("roleUtilityScore"),
                        "priceFitScore": row.get("priceFitScore"),
                        "duplicationPenalty": row.get("duplicationPenalty"),
                        "capsuleFitScore": row.get("capsuleFitScore"),
                    }
                    for row in rows
                ]
                for role, rows in pool.items()
            },
            compatibilitySummary=compatibility_summary,
            compatibilityEdges=compatibility_edges,
            reusableCore=reusable_core,
            shortlist={
                role: [
                    {
                        "itemId": row["itemId"],
                        "title": row["title"],
                        "brand": row.get("brand"),
                        "category": row.get("category"),
                        "normalizedRole": row.get("normalizedRole"),
                        "archetype": row.get("archetype"),
                        "price": row.get("price"),
                        "currency": row.get("currency"),
                        "imageUrl": row["imageUrl"],
                        "productUrl": row.get("productUrl"),
                        "source": row.get("source"),
                        "score": round(float(row["score"]), 4),
                        "relevanceScore": row.get("relevanceScore"),
                        "versatilityScore": row.get("versatilityScore"),
                        "roleUtilityScore": row.get("roleUtilityScore"),
                        "priceFitScore": row.get("priceFitScore"),
                        "duplicationPenalty": row.get("duplicationPenalty"),
                        "capsuleFitScore": row.get("capsuleFitScore"),
                        "shortlistScore": row.get("shortlistScore"),
                        "shortlistReasonTags": row.get("shortlistReasonTags"),
                    }
                    for row in rows
                ]
                for role, rows in (shortlist or {}).items()
            }
            if shortlist is not None
            else None,
            shortlistSummary=shortlist_summary,
            shortlistFeasibility=shortlist_feasibility,
            assembly=assembly,
            debug=pool_debug if payload.debug else None,
        )

    @app.post("/api/retrieval/wardrobe-result", response_model=WardrobeResultResponse)
    def retrieval_wardrobe_result(payload: WardrobeResultRequest) -> WardrobeResultResponse:
        try:
            runtime = _run_core_pipeline(
                payload.selectedImages,
                budget=payload.budget,
                currency=payload.currency,
            )
        except FileNotFoundError as error:
            raise HTTPException(status_code=400, detail=f"Reference image not found: {error}") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        wardrobe_result = build_wardrobe_result(
            grouped_items=runtime["shortlist"],
            assembly=runtime["assembly"],
            budget=payload.budget,
            currency=payload.currency,
        )
        assembly = runtime["assembly"]
        return WardrobeResultResponse(
            wardrobeResult=wardrobe_result,
            debug=(
                {
                    "capsuleScore": assembly.get("capsuleScore", 0.0),
                    "selectionMethod": assembly.get("selectionMethod", "none"),
                    "baselineComparison": {
                        "capsuleScore": (assembly.get("baseline") or {}).get("capsuleScore", 0.0),
                        "selectionMethod": (assembly.get("baseline") or {}).get("selectionMethod", "greedy"),
                        "improved": float(assembly.get("capsuleScore", 0.0)) > float((assembly.get("baseline") or {}).get("capsuleScore", 0.0)),
                    },
                    "metrics": assembly.get("metrics", {}),
                    "notes": assembly.get("debugNotes", []),
                }
                if payload.debug
                else None
            ),
        )

    @app.post("/api/retrieval/wardrobe-result/replace-item", response_model=WardrobeResultResponse)
    def retrieval_replace_wardrobe_item(payload: ReplaceWardrobeItemRequest) -> WardrobeResultResponse:
        try:
            runtime = _run_core_pipeline(
                payload.selectedImages,
                budget=payload.budget,
                currency=payload.currency,
            )
        except FileNotFoundError as error:
            raise HTTPException(status_code=400, detail=f"Reference image not found: {error}") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        wardrobe_result, replacement_assembly = replace_wardrobe_item(
            pool=runtime["pool"],
            shortlist=runtime["shortlist"],
            current_item_ids=payload.currentWardrobeItemIds,
            remove_item_id=payload.removeItemId,
            budget=payload.budget,
            currency=payload.currency,
        )
        return WardrobeResultResponse(
            wardrobeResult=wardrobe_result,
            debug=(
                {
                    "capsuleScore": replacement_assembly.get("capsuleScore", 0.0),
                    "selectionMethod": replacement_assembly.get("selectionMethod", "none"),
                    "baselineComparison": {
                        "capsuleScore": (replacement_assembly.get("baseline") or {}).get("capsuleScore", 0.0),
                        "selectionMethod": (replacement_assembly.get("baseline") or {}).get("selectionMethod", "greedy"),
                        "improved": float(replacement_assembly.get("capsuleScore", 0.0)) > float((replacement_assembly.get("baseline") or {}).get("capsuleScore", 0.0)),
                    },
                    "metrics": replacement_assembly.get("metrics", {}),
                    "notes": replacement_assembly.get("debugNotes", []),
                }
                if payload.debug
                else None
            ),
        )

    return app


app = create_app()
