# Test Data Analysis at the student level
import pandas as pd

# Create a smaller sample file with the first 1000 rows

input_filename = 'data_sandhan_1.csv' 
output_filename = 'first_10000_rows.csv'

try:
    print(f"Reading first 1000 rows from {input_filename}...")
    
    # nrows=1000 limits the memory usage
    df = pd.read_csv(input_filename, nrows=1000)
    
    # Save to the same folder
    df.to_csv(output_filename, index=False)
    
    print(f"✅ Success! Created '{output_filename}' in your folder.")

except FileNotFoundError:
    print(f"❌ Error: Could not find '{input_filename}'. Check if the name is spelled correctly.") 