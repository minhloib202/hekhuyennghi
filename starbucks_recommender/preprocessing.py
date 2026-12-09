"""Load and standardize common Starbucks nutrition CSV formats."""
import re
import pandas as pd
import numpy as np

NUMERIC = ['calories', 'sugar_g', 'caffeine_mg', 'fat_g', 'protein_g', 'carbs_g']
ALIASES = {
    'name': ['beverage', 'product_name', 'drink', 'drink_name', 'item', 'item_name', 'name'],
    'category': ['beverage_category', 'category', 'drink_category', 'type'],
    'size': ['beverage_prep', 'size', 'serving_size', 'preparation'],
    'calories': ['calories', 'calorie', 'energy_kcal'],
    'sugar_g': ['sugars_g', 'sugar_g', 'sugars', 'sugar'],
    'caffeine_mg': ['caffeine_mg', 'caffeine'],
    'fat_g': ['total_fat_g', 'fat_g', 'total_fat', 'fat'],
    'protein_g': ['protein_g', 'protein'],
    'carbs_g': ['total_carbohydrates_g', 'carbohydrates_g', 'carbs_g', 'carbohydrates', 'total_carbohydrate_g'],
}

def norm(s):
    return re.sub(r'[^a-z0-9]+', '_', str(s).lower()).strip('_')

def numeric(series):
    # Handles values such as '150 mg', '3.5 g', 'Varies', '–' and commas.
    return pd.to_numeric(series.astype(str).str.replace(',', '.', regex=False)
                         .str.extract(r'(-?\d+(?:\.\d+)?)', expand=False), errors='coerce')

def load_drinks(source):
    df = pd.read_csv(source, encoding='utf-8-sig', sep=None, engine='python')
    df.columns = [norm(c) for c in df.columns]
    rename = {}
    for target, candidates in ALIASES.items():
        match = next((c for c in candidates if c in df.columns), None)
        if match:
            rename[match] = target
    df = df.rename(columns=rename)
    if 'name' not in df.columns:
        raise ValueError('CSV cần có cột Beverage / name / drink_name.')
    if 'category' not in df.columns:
        df['category'] = 'Khác'
    if 'size' not in df.columns:
        df['size'] = 'Không rõ'
    df['name'] = df['name'].fillna('').astype(str).str.strip()
    df['category'] = df['category'].fillna('Khác').astype(str).str.strip()
    df['size'] = df['size'].fillna('Không rõ').astype(str).str.strip()
    df = df[df['name'].ne('')].copy()
    if not any(col in df.columns for col in NUMERIC):
        raise ValueError('CSV cần ít nhất một cột dinh dưỡng: Calories, Sugars (g), Caffeine (mg), ...')
    for col in NUMERIC:
        df[col] = numeric(df[col]) if col in df.columns else np.nan
    # Missingness is retained to avoid claiming unknown values are zero.
    df = df.drop_duplicates(subset=['name', 'category', 'size']).reset_index(drop=True)
    df['drink_id'] = df.index.astype(str)
    df['display_name'] = df['name'] + ' · ' + df['size']
    return df[['drink_id','name','display_name','category','size'] + NUMERIC]
