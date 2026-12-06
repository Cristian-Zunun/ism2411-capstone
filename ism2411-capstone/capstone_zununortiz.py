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
# 4. Expense Category has extra spaces and typos ("Office Suplies", "Sofware")
# 5. Department has 103 missing values (2.06%) and Days To Pay has 96 missing values (1.92%)
# 6. There are 40  duplicate rows (invoices)
# 7. Days To Pay has 3 impossible values of 9999 days 

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names to lowercase with underscores for cleaner code
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse invoice_date (coerce bad dates to NaT) and drop rows with missing dates
# Reason: an invoice cannot be placed into a monthly or yearly spending timeline without an actual date
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
df = df.dropna(subset=["invoice_date"])

# Fix amount: remove "$" and ",", convert values to float
# Disclaimer: We have to keep negative amounts because they are money vendors OWE to us,
# which are real accounting adjustments that reduce total net spending
df["amount"] = df["amount"].str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False).astype(float)

# Remove impossible values in days_to_pay 
# Reason: 9999 days is a placeholder, not a real payment timeline, and it messes up our averages
df = df[df["days_to_pay"] != 9999]

# Fill missing days_to_pay with the median of each payment_terms group
# Reason: only less than 2% are missing, and using each group's median prevents Net 15 invoices
# from being filled with the overall median of the data (29 days) causing it to be falsely marked as late
df["days_to_pay"] = df["days_to_pay"].fillna(
    df.groupby("payment_terms")["days_to_pay"].transform("median")
)

# Fill missing department with "Unknown"
# Reason: preserves valid invoices for vendor, payment-term, and monthly spending analysis
df["department"] = df["department"].fillna("Unknown")

# Fix expense_category typos: clean spaces and casing first, then fix those typos found
# Reason: prevents the same category from being split across multiple labels during grouping
df["expense_category"] = df["expense_category"].str.strip().str.title()
df["expense_category"] = df["expense_category"].replace(
    {"Office Suplies": "Office Supplies", "Sofware": "Software"}
)

# Remove exact duplicate rows
# Reason: duplicate rows represent invoices entered twice and would double-count spending
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["terms_days"] = df["payment_terms"].str.replace("Net ", "", regex=False).astype(int)
df["is_late"] = df["days_to_pay"] > df["terms_days"]
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTotal net spend by department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))