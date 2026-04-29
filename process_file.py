# process_file.py
import pandas as pd
import datetime as dt
from agent import process_email  # Import the function from agent.py

# Path to the Excel file
file_path = 'data/input.xlsx'

# Read the Excel file
df = pd.read_excel(file_path)


df['Classifier'] = df['Classifier'].astype('object')
df['Response'] = df['Response'].astype('object')
df['Status'] = df['Status'].astype('object')
df['DT'] = df['DT'].astype('object')


# Process only rows where 'Status' is blank (empty or NaN)
for index, row in df.iterrows():
    # Check if 'Status' is blank (empty or NaN)
    if pd.isna(row['Status']) or row['Status'] == '':
        email_body = row['EMAIL']
        if pd.isna(email_body) or str(email_body).strip().lower() == "nan":
            email_body = ""
        unique_id = row['ID']  # Get the unique ID for this row
        
        # Call the agent processing function and get the output
        output = process_email(email_body)

        try:
            parts = output.split('|')
            classifier = parts[0].split(':')[-1].strip()
            response = parts[1].split(':')[-1].strip()
            if response.upper() == "NO RESPONSE":
                response = ""
        except:
            classifier = "Audit Needed"
            response = output
        
        
        print(f"Classifer: {classifier}")
        print(f"Response: {response}")

        # Update the Excel file with classifier, response, status, and timestamp
        df.loc[df['ID'] == unique_id, 'Classifier'] = classifier
        df.loc[df['ID'] == unique_id, 'Response'] = response
        df.loc[df['ID'] == unique_id, 'Status'] = "Complete"
        df.loc[df['ID'] == unique_id, 'DT'] = dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# Save the updated DataFrame back to the Excel file
df.to_excel(file_path, index=False)
print("Processing complete: Emails with a blank Status were processed and updated.")
