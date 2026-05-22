from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indexes"

DATASET_SLUG = "asaniczka/tmdb-movies-dataset-2023-930k-movies"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_FILTERS = {
    "min_year": 1970,
    "max_year": None,
    "min_runtime": 45,
    "max_runtime": 140,
    "min_vote_average": 5.5,
    "min_vote_count": 50,
    "language": None,
    "include_adult": False,
}
