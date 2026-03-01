import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

def pre(df, targetColumn, ordinal_mappings=None):

    df = df.copy()

    if ordinal_mappings is None:
        ordinal_mappings = {}

    X = df.drop(columns=[targetColumn])
    y = df[targetColumn]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    totalrows = len(X_train)
    colstodrop = []

    if totalrows > 10000:
        threshold = 0.5
    elif totalrows > 1000:
        threshold = 0.4
    else:
        threshold = 0.3

    for col in X_train.columns:
        miss_ratio = X_train[col].isna().sum() / totalrows
        if miss_ratio >= threshold:
            colstodrop.append(col)

    for col in X_train.columns:

        if col in colstodrop:
            continue

        unique_ratio = X_train[col].nunique() / totalrows

        if unique_ratio > 0.7:
            colstodrop.append(col)
            continue

        if X_train[col].dtype == "object":
            if X_train[col].nunique() > 50:
                colstodrop.append(col)
                continue

        col_lower = col.lower()
        if any(word in col_lower for word in ["id", "name", "ticket", "code", "number"]):
            if unique_ratio > 0.5:
                colstodrop.append(col)

    X_train = X_train.drop(columns=colstodrop)
    X_test = X_test.drop(columns=colstodrop)

    numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns

    for col in numeric_cols:
        if X_train[col].isna().sum() > 0:
            skew = X_train[col].skew()
            fill_value = X_train[col].mean() if -0.5 <= skew <= 0.5 else X_train[col].median()
            X_train[col] = X_train[col].fillna(fill_value)
            X_test[col] = X_test[col].fillna(fill_value)

    for col in categorical_cols:
        if X_train[col].isna().sum() > 0:
            mode_val = X_train[col].mode()[0]
            X_train[col] = X_train[col].fillna(mode_val)
            X_test[col] = X_test[col].fillna(mode_val)

    for col in numeric_cols:

        if X_train[col].nunique() < 10:
            continue

        skew = X_train[col].skew()

        if -0.5 <= skew <= 0.5:
            mean = X_train[col].mean()
            std = X_train[col].std()
            lower = mean - 3 * std
            upper = mean + 3 * std
        else:
            Q1 = X_train[col].quantile(0.25)
            Q3 = X_train[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

        X_train[col] = np.clip(X_train[col], lower, upper)
        X_test[col] = np.clip(X_test[col], lower, upper)

    for col, order in ordinal_mappings.items():
        if col in X_train.columns:
            mapping = {v: i for i, v in enumerate(order)}
            X_train[col] = X_train[col].map(mapping)
            X_test[col] = X_test[col].map(mapping)

    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns

    for col in categorical_cols:

        if col in ordinal_mappings:
            continue

        n_unique = X_train[col].nunique()

        if n_unique <= 10:
            d_train = pd.get_dummies(X_train[col], prefix=col, drop_first=True)
            d_test = pd.get_dummies(X_test[col], prefix=col, drop_first=True)

            X_train = pd.concat([X_train.drop(columns=[col]), d_train], axis=1)
            X_test = pd.concat([X_test.drop(columns=[col]), d_test], axis=1)

        elif n_unique <= 30:
            freq = X_train[col].value_counts(normalize=True)
            X_train[col] = X_train[col].map(freq)
            X_test[col] = X_test[col].map(freq).fillna(0)

        else:
            X_train = X_train.drop(columns=[col])
            X_test = X_test.drop(columns=[col])

    X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)

  
    corr_matrix = X_train.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    high_corr_cols = [col for col in upper.columns if any(upper[col] > 0.9)]

    X_train = X_train.drop(columns=high_corr_cols)
    X_test = X_test.drop(columns=high_corr_cols)
    

    train_clean = pd.concat([X_train, y_train], axis=1)
    test_clean = pd.concat([X_test, y_test], axis=1)

    cleaned_dataset = pd.concat([train_clean, test_clean], axis=0)
    cleaned_dataset = cleaned_dataset.reset_index(drop=True)

    return cleaned_dataset, X_train, X_test, y_train, y_test