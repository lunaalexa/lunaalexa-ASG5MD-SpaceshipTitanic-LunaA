import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.config import (
    DATA_RAW_DIR, DATA_ING_DIR, TARGET_COL, NUM_FEATURES, CAT_FEATURES, RANDOM_STATE, TEST_SIZE,
)

def ingest_data() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_ING_DIR.mkdir(parents=True, exist_ok=True)

    raw_file = DATA_RAW_DIR / "train.csv"
    if not raw_file.exists():
        raise FileNotFoundError(f"File {raw_file} not found! insert dataset to data/raw/")
    
    df = pd.read_csv(raw_file)
    assert not df.empty, "Dataset is empty"

    out_file = DATA_ING_DIR / "train_ingested.csv"
    df.to_csv(out_file, index=False)
    print(f"Data ingested: {raw_file} → {out_file}")

def feature_engineering(df: pd.DataFrame)-> pd.DataFrame:
    """Apply comprehensive feature engineering"""
    df = df.copy()
    
    # Extract features from Cabin
    df['Deck'] = df['Cabin'].apply(lambda x: x.split('/')[0] if pd.notna(x) else 'Unknown')
    df['Cabin_num'] = df['Cabin'].apply(lambda x: x.split('/')[1] if pd.notna(x) else -1).astype(float)
    df['Side'] = df['Cabin'].apply(lambda x: x.split('/')[2] if pd.notna(x) else 'Unknown')
    
    # Extract group and individual from PassengerId
    df['Group'] = df['PassengerId'].apply(lambda x: x.split('_')[0])
    df['Group_size'] = df.groupby('Group')['Group'].transform('count')
    df['Solo'] = (df['Group_size'] == 1).astype(int)
    
    # Extract first and Last name
    df['FirstName'] = df['Name'].apply(lambda x: x.split()[0] if pd.notna(x) else 'Unknown')
    df['LastName'] = df['Name'].apply(lambda x: x.split()[-1] if pd.notna(x) else 'Unknown')
    df['Family_size'] = df.groupby('LastName')['LastName'].transform('count')
    
    # Total spending features
    spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    df['TotalSpending'] = df[spending_cols].sum(axis=1)
    df['HasSpending'] = (df['TotalSpending'] > 0).astype(int)
    df['NoSpending'] = (df['TotalSpending'] == 0).astype(int)
    
    # Spending ratios
    for col in spending_cols:
        df[f'{col}_ratio'] = df[col] / (df['TotalSpending'] + 1)
    
    # Age groups
    df['Age_group'] = pd.cut(df['Age'], bins=[0, 12, 18, 30, 50, 100], 
                              labels=['Child', 'Teen', 'Young_Adult', 'Adult', 'Senior'])
    df['Age_group'] = df['Age_group'].astype(str)
    
    # Missing value indicators
    df['Age_missing'] = df['Age'].isna().astype(int)
    df['CryoSleep_missing'] = df['CryoSleep'].isna().astype(int)
    
    cat_cols_to_fix = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side', 'Age_group']
    for col in cat_cols_to_fix:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df

def load_frame() -> pd.DataFrame:
    path = DATA_ING_DIR / "train_ingested.csv"
    df = pd.read_csv(path)
    df = feature_engineering(df)
    return df


def split_features_target(df: pd.DataFrame):
    X = df[NUM_FEATURES+CAT_FEATURES]
    y = df[TARGET_COL].astype(int)
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series):
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)
