import pandas as pd
import os

# 1. Use the EXACT path you provided
input_path = '/Users/ravindrapathak/qidanalysis/data/section_sub_section_topic_mapping - section_sub_section_topic_mapping.csv'

# Check if file exists to avoid errors
if not os.path.exists(input_path):
    print(f"Error: File not found at {input_path}")
    print("Please check the file name or path.")
    exit()

print(f"Loading data from: {input_path}...")
map_df = pd.read_csv(input_path)

# Strip whitespace
map_df['section_name'] = map_df['section_name'].str.strip()
map_df['sub_section_name'] = map_df['sub_section_name'].str.strip()

# 2. Define the UPSC Logical Sequence
upsc_sequences = {
    "History (Ancient India)": [
        "Pre-Historic Period", "Prehistory", "Indus Valley Civilization", "Protohistory", 
        "Vedic Period", "Vedic Age", "Buddhism And Jainism", "Religious Reforms",
        "Mahajanapadas", "Mauryan Empire", "Mauryan Period", 
        "Post-Mauryan Period", "Sangam Age", "Gupta Age", "Post-Gupta Period"
    ],
    "History (Medieval India)": [
        "Early Medieval (North India)", "Early Medieval (South India)", 
        "Delhi Sultanate", "Vijaynagar Empire", "Bhakti And Sufi Movement", 
        "Mughal Empire", "Maratha Confederacy", "Sur Dyansty"
    ],
    "History (Modern India)": [
        "The Advent Of Europeans In India", "British Expansion In India", 
        "Economic Impact Of British Rule", "Socio-Religious Reform Movements", 
        "Revolt Of 1857", "Indian National Movement (1885-1905)", 
        "Indian National Movement (1905-1918)", "Indian National Movement (1918-1947)", 
        "Constitutional Development", "Governor Generals And Viceroys"
    ],
    "Polity And Governance": [
        "Historical underpinnings", "Evolution And Making Of The Constitution", 
        "Salient Features Of The Constitution", "The Preamble", 
        "Union And Its Territory", "Citizenship", "Fundamental Rights", 
        "Directive Principles Of State Policy (Dpsp)", "Fundamental Duties", 
        "Amendment Of Constitution", "Basic Structure Of The Constitution", 
        "Parliamentary System", "Federal System", "Centre-State Relations", 
        "Inter-State Relations", "Emergency Provisions", "President", 
        "Vice-President", "Prime Minister", "Central Council Of Ministers", 
        "Parliament", "Supreme Court", "Governor", "Chief Minister", 
        "State Legislature", "High Court", "Panchayati Raj", "Municipalities",
        "Constitutional Bodies", "Non-Constitutional Bodies"
    ],
    "Economics (Macroeconomics)": [
        "Introduction", "National Income Accounting", "Money And Banking", 
        "Inflation", "Public Finance", "External Sector", "International Economic Organizations"
    ],
    "Geography": [
        "Geomorphology", "Climatology", "Oceanography", "Biogeography", 
        "Physical Geography Of India", "Drainage System", "Climate Of India", 
        "Soils In India", "Natural Vegetation", "Agriculture", "Resources", 
        "Transport And Communication"
    ]
}

# 3. Logic to Assign "Learning Rank"
def get_sequence_order(row):
    section = row['section_name']
    sub_section = row['sub_section_name']
    
    if section in upsc_sequences:
        seq_list = upsc_sequences[section]
        if sub_section in seq_list:
            return seq_list.index(sub_section)
        else:
            return 999 + row['sub_section_id']
    else:
        return row['sub_section_id']

# 4. Process
unique_subs = map_df[['section_name', 'sub_section_name', 'sub_section_id']].drop_duplicates()
unique_subs['learning_rank'] = unique_subs.apply(get_sequence_order, axis=1)
sorted_curriculum = unique_subs.sort_values(['section_name', 'learning_rank'])

# 5. Create "Next" and "Prerequisite" pointers
sorted_curriculum['prerequisite'] = sorted_curriculum.groupby('section_name')['sub_section_name'].shift(1)
sorted_curriculum['next_topic'] = sorted_curriculum.groupby('section_name')['sub_section_name'].shift(-1)

sorted_curriculum['prerequisite'] = sorted_curriculum['prerequisite'].fillna("Subject Start")
sorted_curriculum['next_topic'] = sorted_curriculum['next_topic'].fillna("Subject Complete")

# 6. Save locally
output_file = 'upsc_recommendation_map.csv'
sorted_curriculum.to_csv(output_file, index=False)

print(f"Success! Recommendation Map created at: {os.getcwd()}/{output_file}")
