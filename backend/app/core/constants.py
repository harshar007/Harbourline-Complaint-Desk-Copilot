"""Project-wide constants derived from the HCL-GUVI Harbourline specification."""

from pathlib import Path

# Repository paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATABASES_DIR = DATA_DIR / "databases"
VECTOR_STORES_DIR = DATA_DIR / "vector_stores"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RAW_COMPLAINTS_PATH = RAW_DATA_DIR / "complaints_sample.parquet"
RAW_REGULATIONS_PATH = RAW_DATA_DIR / "regulations.jsonl"
CLEAN_COMPLAINTS_PATH = PROCESSED_DATA_DIR / "complaints_cleaned.parquet"
CLEAN_REGULATIONS_PATH = PROCESSED_DATA_DIR / "regulations_cleaned.jsonl"
DEFAULT_SQLITE_PATH = DATABASES_DIR / "harbourline.db"

# Expected dataset contract (from HCL-GUVI specification)
DATASET_DOWNLOAD_URL = (
    "https://drive.google.com/file/d/1tCWFq0pwMvCcAHmqbVwT9-OVSJNbCdVO/view?usp=sharing"
)
EXPECTED_COMPLAINTS_ROWS = 30_000
EXPECTED_COMPLAINTS_COLS = 16
EXPECTED_COMPLAINTS_COLUMNS = (
    "complaint_id",
    "date_received",
    "product",
    "sub_product",
    "issue",
    "sub_issue",
    "narrative",
    "company",
    "state",
    "tags",
    "submitted_via",
    "company_response",
    "company_public_response",
    "timely_response",
    "relief",
    "narrative_words",
)
EXPECTED_REGULATIONS_ROWS = 136
EXPECTED_REGULATIONS_COLUMNS = (
    "regulation",
    "part",
    "section",
    "heading",
    "text",
)
EXPECTED_REGULATION_COUNTS = {
    "Regulation E": 27,
    "Regulation Z": 58,
    "Regulation F": 15,
    "Regulation V": 36,
}

# Product taxonomy: 14 raw CFPB product names -> 7 canonical product groups
PRODUCT_GROUPS = (
    "Credit reporting",
    "Debt collection",
    "Bank account",
    "Credit or prepaid card",
    "Mortgage",
    "Money transfer",
    "Loans and other",
)

PRODUCT_TO_GROUP_MAP = {
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Debt collection": "Debt collection",
    "Checking or savings account": "Bank account",
    "Credit card or prepaid card": "Credit or prepaid card",
    "Credit card": "Credit or prepaid card",
    "Prepaid card": "Credit or prepaid card",
    "Mortgage": "Mortgage",
    "Money transfer, virtual currency, or money service": "Money transfer",
    "Vehicle loan or lease": "Loans and other",
    "Student loan": "Loans and other",
    "Payday loan, title loan, or personal loan": "Loans and other",
    "Payday loan, title loan, personal loan, or advance loan": "Loans and other",
    "Debt or credit management": "Loans and other",
}

# Column governance / leakage prevention
IDENTIFIER_COLUMNS = ("complaint_id",)
TARGET_COLUMN = "relief"
CONSTANT_DROP_COLUMNS = ("submitted_via",)
LEAKAGE_COLUMNS = (
    "company_response",
    "company_public_response",
    "timely_response",
)
ALLOWED_RELIEF_FEATURE_COLUMNS = (
    "date_received",
    "product",
    "product_group",
    "sub_product",
    "issue",
    "sub_issue",
    "narrative",
    "narrative_words",
    "company",
    "state",
    "tags",
)

# Relief response labels (for reference/validation only; never used as model inputs)
RELIEF_RESPONSE_LABELS = (
    "Closed with monetary relief",
    "Closed with non-monetary relief",
)

# Temporal train/test split (strict time split to prevent future leakage)
TRAIN_YEARS = (2021, 2022)
TEST_YEAR = 2023

# Relief probability risk bands (initial spec defaults; validated during Phase 3)
RISK_BAND_LOW_MAX = 0.25
RISK_BAND_MEDIUM_MAX = 0.50

# Evaluation targets (HCL-GUVI rubric)
TARGET_RELIEF_ROC_AUC = 0.70
TARGET_CLASSIFIER_MACRO_F1 = 0.75
TARGET_RAG_PRECISION_AT_3 = 0.80  # >= 8 of 10 test questions
REQUIRED_SAFETY_TESTS = 6

# Protected/fairness tags tracked in Responsible AI audits
FAIRNESS_TAG_VALUES = (
    "Older American",
    "Servicemember",
    "Older American, Servicemember",
)


def map_product_group(product_name: str) -> str:
    """Map a raw CFPB product name to one of the 7 canonical product groups."""
    if product_name not in PRODUCT_TO_GROUP_MAP:
        raise ValueError(f"Unknown product name: {product_name!r}")
    return PRODUCT_TO_GROUP_MAP[product_name]


def get_risk_band(probability: float) -> str:
    """Convert relief probability into Low / Medium / High risk band."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Probability must be between 0 and 1, got {probability}")
    if probability < RISK_BAND_LOW_MAX:
        return "Low"
    if probability < RISK_BAND_MEDIUM_MAX:
        return "Medium"
    return "High"
