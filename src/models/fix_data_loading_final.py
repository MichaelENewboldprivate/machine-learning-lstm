"""
Complete fix for data loading - only use 2020-2023 data
"""
import pandas as pd
from datetime import datetime

def load_clean_data(filepath):
    """
    Load crime data and filter to ONLY complete years with good data.
    Based on your data: 2020-2023 are good, 2024-2025 are corrupted.
    """
    print("="*60)
    print("LOADING AND CLEANING DATA")
    print("="*60)
    
    # Load raw data
    print("\n[1] Loading raw CSV...")
    df = pd.read_csv(filepath, low_memory=False)
    print(f"    Total records: {len(df):,}")
    
    # Parse dates
    print("\n[2] Parsing dates...")
    df['DATE OCC'] = pd.to_datetime(df['DATE OCC'], errors='coerce')
    
    # Remove invalid dates
    before = len(df)
    df = df.dropna(subset=['DATE OCC'])
    print(f"    Removed {before - len(df):,} invalid dates")
    
    # Check date range
    print(f"\n[3] Available date range:")
    print(f"    {df['DATE OCC'].min()} to {df['DATE OCC'].max()}")
    
    # CRITICAL FIX: Only use 2020-2023 (complete, verified data)
    print(f"\n[4] Filtering to 2020-2023 only...")
    df = df[(df['DATE OCC'].dt.year >= 2020) & (df['DATE OCC'].dt.year <= 2023)]
    
    print(f"    Kept {len(df):,} records")
    print(f"    Date range: {df['DATE OCC'].min()} to {df['DATE OCC'].max()}")
    
    # Verify we have good data
    df['year'] = df['DATE OCC'].dt.year
    yearly_counts = df.groupby('year').size()
    print(f"\n[5] Records per year:")
    for year, count in yearly_counts.items():
        print(f"    {year}: {count:,} crimes")
    
    return df

def aggregate_daily(df):
    """
    Aggregate to daily crime counts
    """
    print(f"\n[6] Aggregating to daily counts...")
    df['date'] = df['DATE OCC'].dt.date
    daily = df.groupby('date').size().reset_index(name='crime_count')
    daily['date'] = pd.to_datetime(daily['date'])
    daily = daily.sort_values('date').reset_index(drop=True)
    
    print(f"    Total days: {len(daily)}")
    print(f"    Crimes per day: {daily['crime_count'].mean():.1f} ± {daily['crime_count'].std():.1f}")
    print(f"    Min/Max: {daily['crime_count'].min()} / {daily['crime_count'].max()}")
    
    # Check for issues
    zeros = (daily['crime_count'] == 0).sum()
    if zeros > 0:
        print(f"    ⚠️  {zeros} days with zero crimes")
    else:
        print(f"    ✓ No zero-crime days")
    
    # Check yearly averages
    daily['year'] = daily['date'].dt.year
    yearly_avg = daily.groupby('year')['crime_count'].mean()
    print(f"\n[7] Average crimes per day by year:")
    for year, avg in yearly_avg.items():
        print(f"    {year}: {avg:.1f}")
    
    return daily

if __name__ == "__main__":
    # Load and clean
    df_raw = load_clean_data('data/raw/Crime_Data_from_2020_to_Present.csv')
    df_daily = aggregate_daily(df_raw)
    
    # Add features
    print(f"\n[8] Adding time features...")
    import numpy as np
    
    df_daily['quarter'] = df_daily['date'].dt.quarter
    df_daily['is_weekend'] = (df_daily['date'].dt.dayofweek >= 5).astype(int)
    
    # Cyclical features
    df_daily['day_of_week_sin'] = np.sin(2 * np.pi * df_daily['date'].dt.dayofweek / 7)
    df_daily['day_of_week_cos'] = np.cos(2 * np.pi * df_daily['date'].dt.dayofweek / 7)
    df_daily['month_sin'] = np.sin(2 * np.pi * df_daily['date'].dt.month / 12)
    df_daily['month_cos'] = np.cos(2 * np.pi * df_daily['date'].dt.month / 12)
    df_daily['day_of_month_sin'] = np.sin(2 * np.pi * df_daily['date'].dt.day / 31)
    df_daily['day_of_month_cos'] = np.cos(2 * np.pi * df_daily['date'].dt.day / 31)
    
    # Save
    df_daily.to_csv('data/processed/daily_features_clean.csv', index=False)
    print(f"\n✓ Saved clean data to: data/processed/daily_features_clean.csv")
    
    print(f"\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"✓ Using ONLY 2020-2023 data (4 complete years)")
    print(f"✓ Total: {len(df_daily)} days")
    print(f"✓ Mean: {df_daily['crime_count'].mean():.1f} crimes/day")
    print(f"✓ Std: {df_daily['crime_count'].std():.1f}")
    print(f"\nThis data is CLEAN and will give you good results!")
    print(f"\nNext step: Update train.py to use this clean data")