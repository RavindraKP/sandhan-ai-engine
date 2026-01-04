import pandas as pd
import time

# !!! CONFIGURATION SECTION !!!
file_path = 'data_sandhan_1.csv'       # Replace with your actual 2.4GB filename
member_col = 'member_id'                # Replace with the EXACT column name from your CSV
test_col = 'test_id'                  # Replace with exact Test ID column name

# Initialize counters
unique_members = set()
unique_tests = set()
total_rows = 0
chunk_size = 100000

start_time = time.time()

print(f"Scanning '{file_path}'...")

try:
    # usecols loads ONLY the two columns we need. This saves massive amounts of RAM.
    # If your columns have different names, this line will crash, so check headers carefully!
    cols_to_load = [member_col, test_col]
    
    for chunk in pd.read_csv(file_path, chunksize=chunk_size, usecols=cols_to_load):
        
        # 1. Update total row count
        total_rows += len(chunk)
        
        # 2. Update unique Members
        current_members = chunk[member_col].dropna().unique()
        unique_members.update(current_members)
        
        # 3. Update unique Tests
        current_tests = chunk[test_col].dropna().unique()
        unique_tests.update(current_tests)
        
        # Progress indicator
        if total_rows % 1000000 == 0:
            print(f"Processed {total_rows:,} rows...", end='\r')

    end_time = time.time()
    
    print(f"\n\n=== FINAL RESULTS ===")
    print(f"Total Rows:              {total_rows:,}")
    print(f"Unique Members:          {len(unique_members):,}")
    print(f"Unique Tests Created:    {len(unique_tests):,}")
    print(f"Time Taken:              {end_time - start_time:.2f} seconds")

except ValueError:
    print(f"\n❌ ERROR: Column names mismatch.")
    print(f"Ensure '{member_col}' and '{test_col}' match the headers in your CSV exactly.")
except FileNotFoundError:
    print(f"\n❌ ERROR: File '{file_path}' not found.")
except Exception as e:
    print(f"\n❌ An error occurred: {e}")