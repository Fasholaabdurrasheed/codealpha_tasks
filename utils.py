import pandas as pd

def format_input(data: dict) -> pd.DataFrame:
    """Convert input dictionary to pandas DataFrame for model prediction."""
    return pd.DataFrame([data])

