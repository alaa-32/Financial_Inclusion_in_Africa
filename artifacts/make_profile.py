# make_profile.py
# Generates a data profiling HTML report with ydata-profiling.
import pandas as pd
from ydata_profiling import ProfileReport

df = pd.read_csv("Financial_inclusion_dataset.csv")
profile = ProfileReport(df, title="Financial Inclusion Profiling Report", explorative=True)
profile.to_file("profiling_report.html")
print("Saved profiling_report.html")
