import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import re

# ------------------------------------------------------------
# Helper: clean price strings
# ------------------------------------------------------------
def clean_price(val):
    if isinstance(val, str):
        val = val.strip()
        # remove trailing 's' (e.g., "247.40s")
        val = re.sub(r's$', '', val)
        # remove commas if any
        val = val.replace(',', '')
    try:
        return float(val)
    except:
        return np.nan

# ------------------------------------------------------------
# Load and reshape CSV (robust version)
# ------------------------------------------------------------
def load_sheet(uploaded_file):
    # Read CSV, skip the last row (the "Downloaded from..." line)
    df = pd.read_csv(uploaded_file, header=0, skipfooter=1, engine='python')
    
    # Check if we have at least 19 columns
    if df.shape[1] < 19:
        st.error(f"CSV has only {df.shape[1]} columns. Expected at least 19.")
        st.stop()
    
    # Extract call block (columns 0-8)
    call_df = df.iloc[:, :9].copy()
    # Extract put block (columns 10-18)
    put_df  = df.iloc[:, 10:19].copy()
    
    # Rename columns to standard names
    call_cols = ['Price', 'IV', 'Delta', 'Gamma', 'Theta', 'Vega', 'IV_Skew', 'Type', 'Last_Trade']
    put_cols  = ['Price', 'IV', 'Delta', 'Gamma', 'Theta', 'Vega', 'IV_Skew', 'Type', 'Last_Trade']
    call_df.columns = call_cols
    put_df.columns  = put_cols
    
    # Add strike column (column 9)
    call_df['Strike'] = df.iloc[:, 9]
    put_df['Strike']  = df.iloc[:, 9]
    
    # Set option type
    call_df['Type'] = 'Call'
    put_df['Type']  = 'Put'
    
    # Combine
    options = pd.concat([call_df, put_df], ignore_index=True)
    
    # Clean price column
    options['Price'] = options['Price'].apply(clean_price)
    
    # Convert numeric columns
    numeric_cols = ['IV', 'Delta', 'Gamma', 'Theta', 'Vega', 'IV_Skew']
    for col in numeric_cols:
        options[col] = pd.to_numeric(options[col], errors='coerce')
    options['Strike'] = pd.to_numeric(options['Strike'], errors='coerce')
    
    # Drop rows where critical data is missing
    options = options.dropna(subset=['Price', 'IV', 'Strike'])
    
    # Convert IV from percentage to decimal
    options['IV'] = options['IV'] / 100.0
    
    # Optional: Show debug info (remove later if not needed)
    st.write(f"Loaded {len(options)} option rows.")
    st.write(f"Unique strikes: {sorted(options['Strike'].unique())}")
    st.write(f"Call count: {len(options[options['Type']=='Call'])}")
    st.write(f"Put count: {len(options[options['Type']=='Put'])}")
    
    return options

# ------------------------------------------------------------
# Estimate underlying from ATM call‑put parity
# ------------------------------------------------------------
def estimate_underlying(options):
    pivot = options.pivot(index='Strike', columns='Type', values='Price')
    pivot = pivot.dropna()
    if pivot.empty:
        # Fallback: use the strike closest to the average of all prices?
        st.warning("No call/put pair found. Using median strike as underlying.")
        return options['Strike'].median()
    pivot['diff'] = np.abs(pivot['Call'] - pivot['Put'])
    return pivot['diff'].idxmin()

# ------------------------------------------------------------
# Black‑Scholes Greeks + Vanna & Charm
# ------------------------------------------------------------
def compute_greeks(options, S, T, r=0.0, q=0.0):
    greeks = options.copy()
    K = greeks['Strike'].values
    sigma = greeks['IV'].values  # already decimal
    
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    phi = norm.pdf(d1)
    N_d1 = norm.cdf(d1)
    N_d2 = norm.cdf(d2)
    
    delta_call = N_d1
    delta_put = N_d1 - 1
    greeks['Delta'] = np.where(greeks['Type'] == 'Call', delta_call, delta_put)
    
    gamma = phi / (S * sigma * np.sqrt(T))
    greeks['Gamma'] = gamma
    
    vega = S * phi * np.sqrt(T)
    greeks['Vega'] = vega
    
    theta_call = - (S * phi * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r*T) * N_d2
    theta_put = - (S * phi * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r*T) * (1 - N_d2)
    greeks['Theta'] = np.where(greeks['Type'] == 'Call', theta_call, theta_put)
    
    vanna = -d2 * vega / sigma
    greeks['Vanna'] = vanna
    
    charm = -phi * ( (r - q) / (sigma * np.sqrt(T)) - d2 / (2 * T) )
    greeks['Charm'] = charm
    
    return greeks

# ------------------------------------------------------------
# Compare two snapshots
# ------------------------------------------------------------
def compare_sheets(df1, df2, label1='Old', label2='New'):
    merged = pd.merge(df1, df2, on=['Strike', 'Type'], suffixes=(f'_{label1}', f'_{label2}'))
    for greek in ['Delta', 'Gamma', 'Theta', 'Vega', 'Vanna', 'Charm']:
        merged[f'diff_{greek}'] = merged[f'{greek}_{label2}'] - merged[f'{greek}_{label1}']
    return merged

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def plot_differences(merged, label1, label2):
    greeks = ['Delta', 'Gamma', 'Theta', 'Vega', 'Vanna', 'Charm']
    types = ['Call', 'Put']
    fig, axes = plt.subplots(nrows=len(greeks), ncols=2, figsize=(16, 20))
    fig.suptitle(f'Greek Changes ({label2} – {label1})', fontsize=18, y=0.98)
    
    for i, greek in enumerate(greeks):
        for j, typ in enumerate(types):
            ax = axes[i, j]
            sub = merged[merged['Type'] == typ]
            if sub.empty:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                ax.set_title(f'{greek} - {typ}')
                continue
            ax.bar(sub['Strike'], sub[f'diff_{greek}'], width=2, color='steelblue', alpha=0.7, edgecolor='black')
            ax.axhline(0, color='red', linestyle='--', linewidth=1)
            ax.set_title(f'{greek} - {typ}')
            ax.set_xlabel('Strike')
            ax.set_ylabel('Difference')
            
            mean = sub[f'diff_{greek}'].mean()
            std = sub[f'diff_{greek}'].std()
            if std > 1e-12:
                outliers = sub[abs(sub[f'diff_{greek}'] - mean) > 2 * std]
                if not outliers.empty:
                    ax.scatter(outliers['Strike'], outliers[f'diff_{greek}'], 
                               color='red', s=80, zorder=5, label='>2σ outlier')
                    ax.legend()
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

# ------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------
st.set_page_config(page_title="Greek Comparator", layout="wide")
st.title("📊 Option Greeks Comparator (with Vanna & Charm)")

st.markdown("""
Upload two snapshots of option Greek data (CSV files from Barchart).  
The app computes the **changes** in Delta, Gamma, Theta, Vega, **Vanna**, and **Charm**  
between the two time points.
""")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Old Snapshot")
    old_file = st.file_uploader("Drag & drop or browse old CSV", type=['csv'], key='old')
with col2:
    st.subheader("New Snapshot")
    new_file = st.file_uploader("Drag & drop or browse new CSV", type=['csv'], key='new')

dte = st.number_input("Days to Expiry (DTE)", min_value=1, max_value=365, value=1, step=1)

if st.button("🚀 Run Comparison"):
    if old_file is None or new_file is None:
        st.error("Please upload both files.")
    else:
        with st.spinner("Processing..."):
            try:
                # Load
                options_old = load_sheet(old_file)
                options_new = load_sheet(new_file)
                
                # Estimate underlying from old snapshot
                S = estimate_underlying(options_old)
                T = dte / 365.0
                
                # Compute Greeks
                greeks_old = compute_greeks(options_old, S, T)
                greeks_new = compute_greeks(options_new, S, T)
                
                # Merge and compute differences
                merged = compare_sheets(greeks_old, greeks_new, label1='Old', label2='New')
                
                # ---- Summary ----
                st.subheader("📋 Summary of Largest Changes")
                summary = f"**Underlying estimated at:** {S:.2f}\n\n"
                summary += "**Top 5 largest absolute changes per Greek:**\n"
                for greek in ['Delta', 'Gamma', 'Theta', 'Vega', 'Vanna', 'Charm']:
                    diff_col = f'diff_{greek}'
                    top = merged.nlargest(5, diff_col, keep='all')[['Strike', 'Type', diff_col]]
                    summary += f"\n**{greek}**\n"
                    if not top.empty:
                        summary += top.to_string(index=False) + "\n"
                    else:
                        summary += "No data\n"
                st.text(summary)
                
                # ---- Chart ----
                st.subheader("📈 Greek Difference Chart")
                fig = plot_differences(merged, 'Old', 'New')
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.stop()
