import pandas as pd
import numpy as np
from datetime import datetime

def load_and_filter_data(filepath, years_to_keep=None):
    """
    Load crime data and filter to recent years only.
    
    Args:
        filepath: Path to raw CSV
        years_to_keep: Number of recent years to keep (None = use all data)
    """
    print("Loading data...")
    df = pd.read_csv(filepath, low_memory=False)
    
    # Use DATE OCC (date occurred) - this is the actual crime date
    print(f"Total records loaded: {len(df):,}")
    
    # Parse date column - let pandas auto-detect format
    df['DATE OCC'] = pd.to_datetime(df['DATE OCC'], errors='coerce')
    
    # Remove rows with invalid dates
    before_drop = len(df)
    df = df.dropna(subset=['DATE OCC'])
    after_drop = len(df)
    if before_drop > after_drop:
        print(f"Dropped {before_drop - after_drop:,} rows with invalid dates")
    
    # Check what date range we have
    min_date = df['DATE OCC'].min()
    max_date = df['DATE OCC'].max()
    print(f"Available date range: {min_date} to {max_date}")
    
    # Filter to recent years if specified
    if years_to_keep is not None:
        # Use the ACTUAL max date in the data, not today's date
        cutoff_date = max_date - pd.DateOffset(years=years_to_keep)
        df = df[df['DATE OCC'] >= cutoff_date]
        print(f"Filtered to {len(df):,} records from last {years_to_keep} years")
        print(f"Using date range: {df['DATE OCC'].min()} to {df['DATE OCC'].max()}")
    else:
        print(f"Using all {len(df):,} records")
    
    return df

def aggregate_daily_counts(df, date_col='DATE OCC'):
    """
    Aggregate crime counts by day.
    """
    # Extract just the date part (ignore time)
    df['date'] = df[date_col].dt.date
    
    # Count crimes per day
    daily_counts = df.groupby('date').size().reset_index(name='crime_count')
    daily_counts['date'] = pd.to_datetime(daily_counts['date'])
    
    # Sort by date
    daily_counts = daily_counts.sort_values('date').reset_index(drop=True)
    
    print(f"\nDaily aggregation complete:")
    print(f"  Total days: {len(daily_counts)}")
    print(f"  Avg crimes per day: {daily_counts['crime_count'].mean():.1f}")
    print(f"  Min/Max per day: {daily_counts['crime_count'].min()}/{daily_counts['crime_count'].max()}")
    
    return daily_counts