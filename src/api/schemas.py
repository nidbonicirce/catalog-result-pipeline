from __future__ import annotations

from pydantic import BaseModel, Field


class RetrievalRequest(BaseModel):
    selectedImages: list[str] = Field(min_length=1)
    topK: int = Field(default=60, ge=1, le=200)
    debug: bool = False


class RetrievalResultItem(BaseModel):
    itemId: str
    title: str
    brand: str | None = None
    category: str | None = None
    normalizedRole: str | None = None
    archetype: str | None = None
    price: float | None = None
    currency: str | None = None
    imageUrl: str
    productUrl: str | None = None
    source: str | None = None
    score: float
    relevanceScore: float | None = None
    versatilityScore: float | None = None
    roleUtilityScore: float | None = None
    priceFitScore: float | None = None
    duplicationPenalty: float | None = None
    capsuleFitScore: float | None = None
    shortlistScore: float | None = None
    shortlistReasonTags: list[str] | None = None


class RetrievalDebugInfo(BaseModel):
    selectedImageIds: list[str]
    rawTopKCount: int
    removedExactDuplicates: int
    removedNearDuplicates: int
    removedByBrandCap: int
    removedByCategoryCap: int
    finalReturnedCount: int
    embeddingModel: str
    faissIndexMeta: dict | None = None


class RetrievalResponse(BaseModel):
    query: dict
    results: list[RetrievalResultItem]
    debug: RetrievalDebugInfo | None = None


class CandidatePoolLimits(BaseModel):
    top: int = 20
    bottom: int = 20
    shoes: int = 12
    outerwear: int = 10
    accessory: int = 8
    other: int = 8


class CandidatePoolRequest(BaseModel):
    selectedImages: list[str] = Field(min_length=1)
    limits: CandidatePoolLimits = Field(default_factory=CandidatePoolLimits)
    budget: float | None = None
    currency: str | None = None
    includeCompatibility: bool = False
    includeShortlist: bool = False
    includeAssembly: bool = False
    debug: bool = False


class WardrobeResultRequest(BaseModel):
    selectedImages: list[str] = Field(min_length=1)
    budget: float | None = None
    currency: str | None = None
    debug: bool = False


class ReplaceWardrobeItemRequest(BaseModel):
    selectedImages: list[str] = Field(min_length=1)
    budget: float | None = None
    currency: str | None = None
    currentWardrobeItemIds: list[str] = Field(min_length=1)
    removeItemId: str
    debug: bool = False


class CandidatePoolDebugInfo(BaseModel):
    roleCountsBefore: dict[str, int]
    roleCountsAfter: dict[str, int]
    unclassifiedCount: int
    averageCapsuleFitScoreByRole: dict[str, float] | None = None
    archetypeCounts: dict[str, int] | None = None
    notes: list[str]


class CompatibilityEdge(BaseModel):
    itemAId: str
    itemBId: str
    pairType: str
    roleCompatibilityScore: float
    styleCompatibilityScore: float
    archetypeCompatibilityScore: float
    priceHarmonyScore: float
    duplicationConflictPenalty: float
    reusePotentialScore: float
    pairCompatibilityScore: float


class ReusableCoreItem(BaseModel):
    itemId: str
    title: str | None = None
    normalizedRole: str | None = None
    archetype: str | None = None
    label: str
    compatibilityDegree: int
    averageCompatibilityScore: float


class ReusableCoreSummary(BaseModel):
    items: list[ReusableCoreItem]
    labelCounts: dict[str, int]
    labels: list[str]


class CompatibilitySummary(BaseModel):
    pairCount: int
    strongPairCount: int
    averagePairCompatibilityScore: float
    pairTypeCounts: dict[str, int]
    pairTypeAverageScores: dict[str, float]
    pairBudgetPressure: dict[str, float]
    looksFeasible: bool


class AssemblyLook(BaseModel):
    items: list[str]
    roles: dict[str, str]
    lookScore: float
    selectionScore: float
    reusedItems: list[str]


class AssemblyBaseline(BaseModel):
    selectionMethod: str
    capsuleScore: float
    metrics: dict


class AssemblyPayload(BaseModel):
    looks: list[AssemblyLook]
    summary: dict
    metrics: dict
    capsuleScore: float
    selectionMethod: str
    debugNotes: list[str]
    baseline: AssemblyBaseline | None = None


class WardrobeResultLook(BaseModel):
    lookId: str
    itemIds: list[str]
    roles: dict[str, str]


class WardrobeResultItem(BaseModel):
    itemId: str
    title: str | None = None
    brand: str | None = None
    normalizedRole: str | None = None
    archetype: str | None = None
    price: float | None = None
    currency: str | None = None
    imageUrl: str
    productUrl: str | None = None
    source: str | None = None
    lookCount: int
    lookIds: list[str]
    whyIncluded: list[str]


class WardrobeResultPayload(BaseModel):
    looks: list[WardrobeResultLook]
    items: list[WardrobeResultItem]
    budgetSummary: dict
    reuseMap: list[dict]
    roleSummary: dict
    userFacingSummary: dict
    warnings: list[str]


class WardrobeResultDebugPayload(BaseModel):
    capsuleScore: float
    selectionMethod: str
    baselineComparison: dict | None = None
    metrics: dict | None = None
    notes: list[str] | None = None


class CandidatePoolResponse(BaseModel):
    query: dict
    pool: dict[str, list[RetrievalResultItem]]
    compatibilitySummary: CompatibilitySummary | None = None
    compatibilityEdges: list[CompatibilityEdge] | None = None
    reusableCore: ReusableCoreSummary | None = None
    shortlist: dict[str, list[RetrievalResultItem]] | None = None
    shortlistSummary: dict | None = None
    shortlistFeasibility: dict | None = None
    assembly: AssemblyPayload | None = None
    debug: CandidatePoolDebugInfo | None = None


class WardrobeResultResponse(BaseModel):
    wardrobeResult: WardrobeResultPayload
    debug: WardrobeResultDebugPayload | None = None
