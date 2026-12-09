"""Content-based ranking with explicit preferences and cosine similarity."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, normalize
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import NUMERIC

MOOD_PROFILES = {
    'Vui vẻ': {'sweet': 0.8, 'caffeine': 0.4, 'light': 0.3},
    'Mệt mỏi': {'sweet': 0.4, 'caffeine': 0.9, 'light': 0.4},
    'Căng thẳng': {'sweet': 0.3, 'caffeine': 0.1, 'light': 0.8},
    'Thư giãn': {'sweet': 0.5, 'caffeine': 0.2, 'light': 0.6},
    'Bình thường': {'sweet': 0.5, 'caffeine': 0.5, 'light': 0.5},
}

def feature_matrix(df):
    num = Pipeline([('impute', SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True)),
                    ('scale', MinMaxScaler())])
    cat = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    transformer = ColumnTransformer([('num', num, NUMERIC), ('cat', cat, ['category'])])
    matrix = transformer.fit_transform(df)
    return normalize(matrix), transformer

def recommend(df, mood='Bình thường', sweetness='Vừa', caffeine='Không quan trọng',
              max_calories=None, category='Tất cả', liked_ids=None, top_k=5):
    """Return ranked drinks. Scores are heuristic compatibility, not probabilities."""
    if df.empty:
        return df.copy()
    liked_ids = set(str(x) for x in (liked_ids or []))
    X, _ = feature_matrix(df)
    numeric_vals = df[NUMERIC].copy()
    # Scaled attributes represent observed ranges; missing values are neutral.
    scaled = {}
    for col in ['sugar_g', 'caffeine_mg', 'calories']:
        s = numeric_vals[col]
        lo, hi = s.min(skipna=True), s.max(skipna=True)
        scaled[col] = ((s-lo)/(hi-lo)).fillna(0.5).to_numpy() if pd.notna(lo) and hi > lo else np.full(len(df), 0.5)
    mood_pref = MOOD_PROFILES[mood]
    sweet_target = {'Ít ngọt': 0.15, 'Vừa': 0.5, 'Ngọt': 0.9}[sweetness]
    caffeine_target = {'Không caffeine': 0.0, 'Ít caffeine': 0.2, 'Không quan trọng': mood_pref['caffeine'], 'Nhiều caffeine': 0.9}[caffeine]
    # For each dimension, 1 means closest to preferred value.
    sweet_match = 1-np.abs(scaled['sugar_g']-sweet_target)
    caffeine_match = 1-np.abs(scaled['caffeine_mg']-caffeine_target)
    light_match = 1-np.abs((1-scaled['calories'])-mood_pref['light'])
    rule_score = 0.4*sweet_match + 0.4*caffeine_match + 0.2*light_match
    # User's liked drinks create a genuine content-based cosine profile.
    liked_rows = df['drink_id'].astype(str).isin(liked_ids).to_numpy()
    if liked_rows.any():
        profile = normalize(X[liked_rows].mean(axis=0).reshape(1, -1))
        similarity = cosine_similarity(X, profile).ravel()
        score = 0.55*similarity + 0.45*rule_score
    else:
        similarity = np.full(len(df), np.nan)
        score = rule_score  # Cold-start: no invented user ratings.
    eligible = np.ones(len(df), dtype=bool)
    if category != 'Tất cả':
        eligible &= df['category'].eq(category).to_numpy()
    if max_calories is not None:
        eligible &= df['calories'].notna().to_numpy() & df['calories'].le(max_calories).to_numpy()
    if caffeine == 'Không caffeine':
        eligible &= df['caffeine_mg'].notna().to_numpy() & df['caffeine_mg'].le(0).to_numpy()
    if caffeine == 'Ít caffeine':
        eligible &= df['caffeine_mg'].notna().to_numpy() & df['caffeine_mg'].le(80).to_numpy()
    if caffeine == 'Nhiều caffeine':
        eligible &= df['caffeine_mg'].notna().to_numpy() & df['caffeine_mg'].ge(80).to_numpy()
    eligible &= ~liked_rows
    out = df.loc[eligible].copy()
    out['score'] = np.round(score[eligible]*100, 1)
    out['cosine_similarity'] = similarity[eligible]
    out['reason'] = [f'Phù hợp mức ngọt {sweetness.lower()}, nhu cầu caffeine và hồ sơ tâm trạng {mood.lower()}.' for _ in range(len(out))]
    return out.sort_values(['score','name'], ascending=[False, True]).head(top_k)
