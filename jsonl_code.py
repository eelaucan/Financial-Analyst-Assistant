# %%
import pandas as pd
import json
import random
import os

df = pd.read_excel("final_cleaned_dataset.xlsx", engine="openpyxl")
id_vars = ["Company Name", "Year", "Period"]
table_cols = [c for c in df.columns if c not in id_vars]

expense_cols = [c for c in df.columns if 'Expenses' in c or 'Cost' in c]
df['Total Expenses'] = df[expense_cols].abs().sum(axis=1)

df = df.sort_values(id_vars)
df['Prev_Sales_Revenue'] = df.groupby('Company Name')['Sales Revenue'].shift(1)
df['Prev_Total_Expenses'] = df.groupby('Company Name')['Total Expenses'].shift(1)

df_small = df.dropna(subset=table_cols, how="all")
train_df = df_small[df_small["Sales Revenue"] != 0].sample(5000, random_state=42)

#%%
assets_liabilities_prompts = [
    "Summarize this balance sheet snippet:\n{table}\n\nAnswer:",
    "Explain the significance of the following items:\n{table}\n\nResponse:",
    "What is the main insight here?\n{table}\n\nInsight:",
    "List three key takeaways from this snippet:\n{table}\n\n1.",
    "How does liquidity look in this snippet?\n{table}\n\nAnalysis:",
    "Provide a recommendation based on:\n{table}\n\nRecommendation:",
    "Identify any red flags or anomalies in the following snippet:\n{table}\n\nFindings:",
    "Provide a brief SWOT analysis based on:\n{table}\n\nSWOT:",
    "Detect any significant trends or changes in:\n{table}\n\nTrends:",
    "Highlight the most investor-relevant takeaway from:\n{table}\n\nTakeaway:"
]

income_expense_prompts = [
    "Calculate the operating margin percentage from:\n{table}\n\nAnswer:",
    "Compute the net margin percentage using:\n{table}\n\nAnswer:",
    "Calculate the expense-to-revenue ratio from:\n{table}\n\nAnswer:",
    "Identify the top three cost drivers based on:\n{table}\n\nResponse:",
    "Compare revenue growth vs. expense growth in:\n{table}\n\nComparison:",
    "Analyze the trend in R&D spending from:\n{table}\n\nAnalysis:",
    "Evaluate the impact of SG&A expenses on operating profit from:\n{table}\n\nDiscussion:",
    "Suggest three cost-saving measures based on:\n{table}\n\nRecommendations:",
    "Break down total expenses into major categories and comment:\n{table}\n\nBreakdown:",
    "Assess the company’s break-even point using:\n{table}\n\nCalculation:",
    "Draft a budget variance report based on:\n{table}\n\nVariance Report:",
    "What is the contribution margin ratio? Use:\n{table}\n\nAnswer:"
]

prefix_map = {
    "Compare revenue growth vs. expense growth":       "<COMPARE>",
    "Detect any significant trends or changes":        "<TREND>",
    "Provide a brief SWOT analysis based on:":         "<SWOT>",
    "Provide a recommendation based on:":              "<RECOMMEND>",
    "Identify any red flags or anomalies":             "<FLAGS>",
    "Highlight the most investor-relevant takeaway":   "<TAKEAWAY>",
    "Summarize this balance sheet snippet:":           "<SUMMARY>",
    "Identify the top three cost drivers based on:":   "<COSTDRIVERS>",
}

#%%
def prefix_prompt(tpl):
    for key, pfx in prefix_map.items():
        if tpl.startswith(key):
            return f"{pfx} {tpl}"
    return f"<IE> {tpl}" if tpl in income_expense_prompts else f"<AL> {tpl}"

all_prompts = [prefix_prompt(tpl) for tpl in income_expense_prompts + assets_liabilities_prompts]


def generate_recommendation_balance_sheet(row):
    """
    For balance sheet recommendation:
    - Working Capital Ratio = Current Assets / Short-Term Liabilities
    - Debt/Equity      = (Short-Term Liabilities + Long-Term Liabilities) / Equity
    """
    curr_assets = row.get('Current Assets', 0)
    st_liab     = row.get('Short-Term Liabilities', 0)
    lt_liab     = row.get('Long-Term Liabilities', 0)
    equity      = row.get('Equity', 0)

    wc_ratio = curr_assets / st_liab if st_liab else float('nan')
    debt_eq  = (st_liab + lt_liab) / equity if equity else float('nan')

    return (
        f"• Working Capital Ratio = {wc_ratio:.2f} ({curr_assets:,}/{st_liab:,})\n"
        f"• Debt/Equity = {debt_eq:.2f}\n"
        "Recommendation: Extend payables terms and accelerate receivables to improve liquidity."
    )


def generate_red_flags(row):
    """
    Identify anomalies on the balance sheet:
    - Missing financial investments
    - Inventories vs annual sales
    - Leverage (long-term debt vs equity)
    """
    flags = []
    if row.get('Financial Investments', 0) == 0:
        flags.append("No financial investments on the balance sheet.")
    if row.get('Inventories', 0) > row.get('Sales Revenue', 0):
        flags.append("Inventories exceed annual sales — obsolescence risk.")
    if row.get('Long-Term Liabilities', 0) > row.get('Equity', 0):
        flags.append("Long-term debt exceeds equity, signaling high leverage.")

    return "• " + ("\n• ".join(flags) or "No immediate red flags detected.")


def generate_takeaway(row):
    """
    Highlight the single most investor-relevant metric:
    - Net margin as net profit / sales
    """
    sales = row.get('Sales Revenue', 0)
    net   = row.get('Net Profit / (Loss) for the Period', 0)
    nm    = net / sales if sales else float('nan')

    return (
        f"• Net Margin = {nm:.1%}\n"
        f"Key takeaway: A net margin of {nm:.1%} highlights efficient profitability."
    )


def generate_compare_growth(row):
    """
    Compare year-over-year growth for revenue and total expenses.
    """
    prev_rev = row.get('Prev_Sales_Revenue')
    prev_exp = row.get('Prev_Total_Expenses')

    if not prev_rev or not prev_exp:
        return "No valid prior-period data; cannot compute growth comparison."

    rev_g = (row['Sales Revenue'] - prev_rev) / prev_rev
    exp_g = (row['Total Expenses'] - prev_exp) / prev_exp

    return (
        f"• Revenue Growth = {rev_g:.1%}\n"
        f"• Expense Growth = {exp_g:.1%}"
    )


def generate_trend_analysis(row):
    """
    Detect whether revenue and expenses are increasing, decreasing, or flat.
    """
    pr = row.get('Prev_Sales_Revenue')
    pe = row.get('Prev_Total_Expenses')

    trend_rev = 'flat' if not pr else ('increasing' if row['Sales Revenue'] > pr else 'decreasing')
    trend_exp = 'flat' if not pe else ('increasing' if row['Total Expenses'] > pe else 'decreasing')

    return (
        f"• Revenue trend: {trend_rev}\n"
        f"• Expense trend: {trend_exp}"
    )


def generate_swot_analysis(row):
    """
    Provide a mini-SWOT based on:
    - Strength/Weakness: operating profit sign
    - Opportunity/Threat: year-over-year revenue growth
    """
    pr = row.get('Prev_Sales_Revenue')
    op = row.get('Operating Profit / (Loss)', 0)

    items = []
    items.append('Strength: Positive operating profit.' if op > 0 else 'Weakness: Operating loss.')

    if pr:
        growth = (row['Sales Revenue'] - pr) / pr
        items.append('Opportunity: Strong revenue growth.' if growth > 0.10 else 'Threat: Sluggish revenue growth.')
    else:
        items.append('Opportunity/Threat: No historical data.')

    return "• " + "\n• ".join(items)



prompt_map = [
    ("Provide a recommendation based on:",   generate_recommendation_balance_sheet),
    ("Identify any red flags or anomalies",   generate_red_flags),
    ("Highlight the most investor-relevant takeaway", generate_takeaway),
]

def generate_ie_fallback(row):
    sales = row.get('Sales Revenue', 0)
    cost  = abs(row.get('Cost of Sales (–)', 0))
    op    = row.get('Operating Profit / (Loss)', 0)
    net   = row.get('Net Profit / (Loss) for the Period', 0)

    gm = (sales - cost) / sales if sales else float('nan')
    om = op / sales if sales else float('nan')
    nm = net / sales if sales else float('nan')

    return (
        f"• Gross Margin: {gm:.1%} (({sales:,} - {cost:,}) / {sales:,})\n"
        f"• Operating Margin: {om:.1%} ({op:,} / {sales:,})\n"
        f"• Net Margin: {nm:.1%} ({net:,} / {sales:,})\n"
        "Recommendation: Analyze cost drivers to improve margins."
    )

def generate_al_completion(row):
    """
    Fallback for asset/liability prompts: current ratio + generic recommendation.
    """
    currA = row.get('Total Assets', 0)
    currL = row.get('Short-Term Liabilities', 0)
    ratio = currA / currL if currL else float('nan')
    return (
        f"• Current Ratio = {ratio:.2f} ({currA:,}/{currL:,})\n"
        "Recommendation: Tighten inventory turnover to improve liquidity."
    )

def generate_summary_balance_sheet(row):
    """
    Summarize key balance-sheet metrics:
      • Current Ratio
      • Working Capital
      • Debt/Equity Ratio
    """
    ca = row.get('Current Assets', 0)
    cl = row.get('Short-Term Liabilities', 0)
    la = row.get('Long-Term Liabilities', 0)
    eq = row.get('Equity', 0)

    curr_ratio  = ca / cl if cl else float('nan')
    working_cap = ca - cl
    de_ratio    = (cl + la) / eq if eq else float('nan')

    return (
        f"• Current Ratio = {curr_ratio:.2f} ({ca:,}/{cl:,})\n"
        f"• Working Capital = {working_cap:,} ({ca:,} − {cl:,})\n"
        f"• Debt/Equity Ratio = {de_ratio:.2f} (({cl:,}+{la:,})/{eq:,})"
    )

def generate_cost_drivers(row):
    """
    Find the top 3 expense line items by absolute size.
    """
    buckets = {
        'Cost of Sales': abs(row.get('Cost of Sales (–)', 0)),
        'Marketing & Distribution': abs(row.get('Marketing, Selling and Distribution Expenses (–)', 0)),
        'General Admin': abs(row.get('General Administrative Expenses (–)', 0)),
        'R&D': abs(row.get('Research and Development Expenses (–)', 0)),
        'Other Op Exp': abs(row.get('Other Operating Expenses (–)', 0)),
    }
    top3 = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)[:3]
    return "• " + "\n• ".join(f"{name}: {amt:,}" for name, amt in top3)


def choose_completion_fn(tpl):
    if tpl.startswith("<SUMMARY>"):
        return generate_summary_balance_sheet
    if tpl.startswith("<COSTDRIVERS>"):
        return generate_cost_drivers

    for key, fn in prompt_map:
        if key in tpl:
            return fn

    if tpl.startswith("<COMPARE>"):    return generate_compare_growth
    if tpl.startswith("<TREND>"):      return generate_trend_analysis
    if tpl.startswith("<SWOT>"):       return generate_swot_analysis
    if tpl.startswith("<RECOMMEND>"):  return generate_recommendation_balance_sheet
    if tpl.startswith("<FLAGS>"):      return generate_red_flags
    if tpl.startswith("<TAKEAWAY>"):   return generate_takeaway

    if tpl.startswith("<AL>"):         return generate_al_completion
    if tpl.startswith("<IE>"):         return generate_ie_fallback

    return generate_ie_fallback

#%%
output_path = "train_all_refactored.jsonl"
with open(output_path, "w", encoding="utf-8") as fout:
    for _, row in train_df.iterrows():
        header = ["|             Item               |    Value    |",
                  "|--------------------------------|------------:|"]
        lines = header.copy()
        for col in table_cols:
            val = row.get(col)
            if pd.isna(val): continue
            lines.append(f"| {col} | {int(val):,} |")
        table_md = "\n".join(lines)

        for tpl in all_prompts:
            prompt = tpl.replace('{table}', table_md)
            fn     = choose_completion_fn(tpl)
            completion = fn(row)
            fout.write(json.dumps({"prompt": prompt, "completion": " " + completion}, ensure_ascii=False) + "\n")

print(f"{output_path} generated with {len(train_df)*len(all_prompts):,} records.")

train_path = "train_split/train.jsonl"
valid_path = "train_split/valid.jsonl"
val_pct    = 0.05
os.makedirs("train_split", exist_ok=True)
with open(output_path, "r", encoding="utf-8") as src, \
     open(train_path, "w", encoding="utf-8") as train_f, \
     open(valid_path, "w", encoding="utf-8") as valid_f:
    for line in src:
        if random.random() < val_pct:
            valid_f.write(line)
        else:
            train_f.write(line)

print(f"Split into {train_path} and {valid_path}")
# %%
