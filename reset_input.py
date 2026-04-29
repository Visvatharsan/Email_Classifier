import pandas as pd

# Load the Excel file
file_path = 'data/input.xlsx'
df = pd.read_excel(file_path)

# Clear the specified columns
df['Classifier'] = ""
df['Response'] = ""
df['Status'] = ""
df['DT'] = ""

# Save the changes back to the Excel file
df.to_excel(file_path, index=False)
print("File reset to initial state.")
