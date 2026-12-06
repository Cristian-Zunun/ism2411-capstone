"""
ISM2411 Capstone — Accounts Payable Ledger Analysis
Author: Cristian Zunun-Ortiz
Date:   12/6/26

Business Questions:
1. Which vendors and terms get paid late most often? (Late means days_to_pay is more than the terms allow.)
2. Which departments spend the most, and on what?
3. Does spending jump at the start or end of the year?

AI Disclosure: I used AI (Gemini) to help troubleshoot pandas syntax (such as grouping by payment
terms to fill missing values and formatting matplotlib charts). I also used it to review my cleaning
steps and make sure it correctly followed the checklist provided.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Data issues observed before cleaning:
# 1. Column names contain spaces and capital letters (ex. - "Invoice Date", "Days To Pay")
# 2. Invoice Date is stored as object (text) with 29 blank ones and 59 bad/mixed-format dates ("TBD" & "2025-13-01")
# 3. Amount is stored as text with "$" and "," symbols, plus 134 negative values 
# 4. Expense Category has extra spaces and misspellings ("Office Suplies", "Sofware")
# 5. Department has 103 missing values (2.06%) and Days To Pay has 96 missing values (1.92%)
# 6. There are 40  duplicate rows (invoices)
# 7. Days To Pay has 3 impossible values of 9999 days 

# ── 2. CLEAN ──────────────────────────────────────────────────