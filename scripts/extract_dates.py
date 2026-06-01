import pandas as pd
import re
from datetime import datetime

# Load your file
df = pd.read_csv('kaggle_data/oil_news_filtered.csv')

def extract_timestamp_from_content(text):
    """Extract ISO timestamp from content."""
    if pd.isna(text):
        return None
    
    text = str(text).strip()
    
    # Pattern 1: ISO timestamp at start: 2007-10-07T09:43:52.09
    iso_pattern = r'^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)'
    match = re.match(iso_pattern, text)
    if match:
        try:
            dt = datetime.fromisoformat(match.group(1))
            return dt.date()
        except:
            pass
    
    # Pattern 2: Look anywhere in first 100 chars for date-like pattern
    # Sometimes there's a dot or space before the timestamp
    loose_pattern = r'(\d{4}-\d{2}-\d{2})[T ]\d{2}:\d{2}:\d{2}'
    match = re.search(loose_pattern, text[:100])
    if match:
        try:
            return datetime.strptime(match.group(1), '%Y-%m-%d').date()
        except:
            pass
    
    return None

# Try extracting
df['proper_date'] = df['Content'].apply(extract_timestamp_from_content)

# Report results
print(f"Successfully extracted dates: {df['proper_date'].notna().sum()} / {len(df)}")

if df['proper_date'].notna().sum() > 0:
    print(f"\nDate range: {df['proper_date'].min()} to {df['proper_date'].max()}")
    print(f"\nYear distribution:")
    df['year'] = pd.to_datetime(df['proper_date']).dt.year
    print(df['year'].value_counts().sort_index())
    
    # Save with proper dates
    df.to_csv('kaggle_data/oil_news_with_dates.csv', index=False)
    print("\n✓ Saved to: kaggle_data/oil_news_with_dates.csv")
else:
    print("\nNo dates found. Let's debug:")
    print("\nFirst 3 Content values (raw):")
    for i in range(3):
        print(f"\nRow {i}:")
        print(f"  Content: {repr(str(df.iloc[i]['Content'])[:100])}")
        print(f"  text_for_sentiment: {repr(str(df.iloc[i]['text_for_sentiment'])[:100])}")
