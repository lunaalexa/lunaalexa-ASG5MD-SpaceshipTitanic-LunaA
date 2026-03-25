from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_ING_DIR = BASE_DIR / "data" / "ingested"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT_PIPELINE = ARTIFACTS_DIR / "spaceship_titanic_pipeline.pkl"

TARGET_COL = "Transported"
DROP_COLS = ["PassengerId", "Name"]

SPENDING_COLS = ['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']
RATIO_FEATURES = [f"{col}_ratio" for col in SPENDING_COLS]

NUM_FEATURES = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck',
                         'Cabin_num', 'Group_size', 'Solo', 'Family_size', 'TotalSpending',
                         'HasSpending', 'NoSpending', 'Age_missing', 'CryoSleep_missing'] + RATIO_FEATURES
CAT_FEATURES = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side', 'Age_group']

RANDOM_STATE = 42
TEST_SIZE = 0.2

MLFLOW_TRACKING_URI = f"sqlite:///{BASE_DIR / 'mlflow.db'}"
MLFLOW_EXP_PIPELINE = "Spaceship Titanic Pipeline"
ACCURACY_THRESHOLD = 0.78