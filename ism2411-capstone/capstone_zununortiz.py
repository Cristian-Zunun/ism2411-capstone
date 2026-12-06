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
steps and make sure it correctly followed the checklist provided. It was a huge help when building my charts.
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

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question 1: Which vendors and terms get paid late most often?
late_by_terms = (df.groupby("payment_terms")["is_late"].mean() * 100).sort_values(ascending=False)
late_by_vendor = (df.groupby("vendor")["is_late"].mean() * 100).sort_values(ascending=False)

print("\nLate payment rate (%) by payment terms:")
print(late_by_terms.round(1))
print("\nLate payment rate (%) by vendor:")
print(late_by_vendor.round(1))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

late_by_terms.plot(kind="bar", ax=axes[0], color=["#d9534f", "#5bc0de", "#5cb85c"])
axes[0].set_title("Late Payment Rate by Payment Terms")
axes[0].set_xlabel("Payment Terms")
axes[0].set_ylabel("Late Invoices (%)")
axes[0].tick_params(axis="x", rotation=0)

late_by_vendor.sort_values().plot(kind="barh", ax=axes[1], color="#4c72b0")
axes[1].set_title("Late Payment Rate by Vendor")
axes[1].set_xlabel("Late Invoices (%)")
axes[1].set_ylabel("Vendor")

plt.tight_layout()
plt.savefig("charts/q1_late_payments.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Net 15 invoices are paid late 51.6% of the time | 27.7% for Net 30 | 25.0% for Net 60
# Suncoast Travel Group is paid late most often at 66.3% of its invoices,
# followed by Keystone Print Shop at 50.2%.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question 2: Which departments spend the most, and on what?
dept_cat = df.pivot_table(
    index="department",
    columns="expense_category",
    values="amount",
    aggfunc="sum",
    fill_value=0
)

dept_order = df.groupby("department")["amount"].sum().sort_values(ascending=False).index
dept_cat = dept_cat.loc[dept_order]
print("\nSpending by department and category:")
print(dept_cat.round(2))

(dept_cat / 1_000_000).plot(kind="bar", stacked=True, figsize=(11, 6), colormap="tab10")
plt.title("Total Net Spending by Department and Expense Category")
plt.xlabel("Department")
plt.ylabel("Total Net Spend ($ Millions)")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Expense Category", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("charts/q2_department_spending.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Information Technology is the top-spending department at $4.82M (24.5% of total
# spend), which is driven mostly by Software ($3.12M [64.8% of IT's spend]), followed by Marketing
# at $3.80M (19.3% of total spend), where 50.5% ($1.92M) goes to Marketing expenses.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question 3: Does spending jump at the start or end of the year?
monthly_spend = df.groupby("month")["amount"].sum()
print("\nMonthly net spending:")
print(monthly_spend.round(2))

month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

plt.figure(figsize=(10, 5))
plt.plot(month_names, monthly_spend.values / 1_000_000, marker="o", linewidth=2.5, color="#2b5c8f")
plt.title("Monthly Accounts Payable Net Spending (2025)")
plt.xlabel("Month")
plt.ylabel("Total Net Spend ($ Millions)")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("charts/q3_monthly_spending.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Spending jumps dramatically at both the start and end of the year — January ($2.82M,
# 14.4% of annual spend) and December ($2.39M, 12.2%) together make up 26.6% of total yearly spending.
# This is far above the $1.44M monthly average from February through November

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")