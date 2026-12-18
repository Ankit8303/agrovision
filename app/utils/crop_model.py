from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    'N',
    'P',
    'K',
    'temperature',
    'humidity',
    'ph',
    'rainfall',
]


def train_crop_recommendation_model(dataset_path):
    """Train the crop classifier using the repository's original notebook settings."""
    dataset_path = Path(dataset_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f'Crop recommendation dataset not found: {dataset_path}')

    dataset = pd.read_csv(dataset_path)
    required_columns = FEATURE_COLUMNS + ['label']
    missing_columns = sorted(set(required_columns) - set(dataset.columns))
    if missing_columns:
        raise ValueError(
            'Crop recommendation dataset is missing columns: '
            + ', '.join(missing_columns)
        )
    if dataset.empty:
        raise ValueError('Crop recommendation dataset is empty')

    features = dataset[FEATURE_COLUMNS]
    target = dataset['label']
    x_train, _, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=2,
    )

    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(x_train, y_train)

    # Startup smoke test: catch a malformed training artifact before serving traffic.
    model.predict(features.iloc[[0]])
    return model
