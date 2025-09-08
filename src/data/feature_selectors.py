import pandas as pd
import numpy as np
import warnings
from sklearn.feature_selection import SequentialFeatureSelector, SelectFromModel
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.preprocessing import StandardScaler

def select_features_with_lasso(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> list:
    """
    Selects features using LASSO (L1) regularization as an embedded method.

    Args:
        X (pd.DataFrame): The input features.
        y (pd.Series): The target variable.
        random_state (int): Random state for reproducibility.

    Returns:
        list: A list of the selected feature names.
    """
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise TypeError("X must be a pandas DataFrame and y must be a pandas Series.")

    print("Starting feature selection with LASSO...")

    # Scale the data before applying LASSO for better performance.
    # LASSO is sensitive to the scale of features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Use LassoCV to automatically find the best alpha (regularization strength).
    # Increased max_iter to ensure convergence.
    lasso = LassoCV(cv=5, random_state=random_state, max_iter=10000, n_jobs=-1).fit(X_scaled, y)

    # Use SelectFromModel to pick features where the coefficient is non-zero.
    # A small threshold ensures that features with coefficients very close to zero are removed.
    selector = SelectFromModel(lasso, prefit=True, threshold=1e-5)
    
    selected_mask = selector.get_support()
    selected_features = list(X.columns[selected_mask])

    print(f"Selected {len(selected_features)} features using LASSO: {selected_features}")
    return selected_features


def select_features_with_wrapper(X: pd.DataFrame, y: pd.Series, k: int = 20, direction: str = 'forward', random_state: int = 42) -> list:
    """
    Selects features using a wrapper method (Forward Selection or Backward Elimination).
    This function is computationally intensive.
    """
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise TypeError("X must be a pandas DataFrame and y must be a pandas Series.")

    print(f"Starting wrapper-based feature selection (direction: {direction}) to select {k} features...")
    
    estimator = LogisticRegression(max_iter=200, solver='liblinear', random_state=random_state)

    sfs = SequentialFeatureSelector(
        estimator,
        n_features_to_select=k,
        direction=direction,
        scoring='accuracy',
        cv=3,
        n_jobs=-1
    )

    sfs.fit(X, y)

    selected_features = list(X.columns[sfs.get_support()])
    
    print(f"Selected {len(selected_features)} features using {direction} selection.")
    return selected_features


def select_features_by_correlation(X: pd.DataFrame, threshold: float = 0.95) -> list:
    """
    Identifies and returns a list of highly correlated features to be removed.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
        
    print(f"Checking for highly correlated features with a threshold of {threshold}...")
    
    numeric_cols = X.select_dtypes(include=np.number).columns
    if len(numeric_cols) < 2:
        return []

    corr_matrix = X[numeric_cols].corr().abs()
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper_triangle.columns if any(upper_triangle[column] > threshold)]
    
    if to_drop:
        print(f"Found {len(to_drop)} highly correlated features to remove: {to_drop}")
    else:
        print("No highly correlated features found above the threshold.")
        
    return to_drop
