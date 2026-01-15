import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load datasets
trades = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")
 
# Date preprocessing 

# Trades: unix ms → datetime → remove timezone → daily
trades['Timestamp'] = pd.to_datetime(trades['Timestamp'], unit='ms', utc=True)
trades['date'] = trades['Timestamp'].dt.tz_convert(None).dt.floor('D')

# Sentiment: already daily → ensure same format
sentiment['date'] = pd.to_datetime(sentiment['date']).dt.floor('D')


print("Trade date range:")
print(trades['date'].min(), "to", trades['date'].max())

print("\nSentiment date range:")
print(sentiment['date'].min(), "to", sentiment['date'].max())
 
# Merge datasets 
df = trades.merge(
    sentiment[['date', 'classification', 'value']],
    on='date',
    how='left'
)

# Remove trades without sentiment info
df = df.dropna(subset=['classification'])
 
# Data cleaning 
df['Closed PnL'] = pd.to_numeric(df['Closed PnL'], errors='coerce')
df['Size USD'] = pd.to_numeric(df['Size USD'], errors='coerce')
df['Fee'] = pd.to_numeric(df['Fee'], errors='coerce')

df = df.dropna(subset=['Closed PnL', 'Size USD'])
 
# Feature engineering 
df['is_profitable'] = df['Closed PnL'] > 0
df['abs_pnl'] = df['Closed PnL'].abs()
df['risk_size_usd'] = df['Size USD']

df['direction_encoded'] = df['Direction'].map({
    'LONG': 1,
    'SHORT': -1
})

df['fee_ratio'] = df['Fee'] / df['Size USD']
 
# Analysis 
avg_pnl = df.groupby('classification')['Closed PnL'].mean()
win_rate = df.groupby('classification')['is_profitable'].mean()
avg_risk = df.groupby('classification')['risk_size_usd'].mean()
direction_bias = pd.crosstab(
    df['classification'],
    df['Direction'],
    normalize='index'
)

trader_consistency = (
    df.groupby(['Account', 'classification'])['Closed PnL']
      .mean()
      .unstack()
)
 
# Output results 
print("\nAverage PnL by Market Sentiment:")
print(avg_pnl)

print("\nWin Rate by Market Sentiment:")
print(win_rate)

print("\nAverage Trade Size (USD) by Market Sentiment:")
print(avg_risk)

print("\nDirection Bias by Market Sentiment:")
print(direction_bias)

print("\nSample Trader Consistency Table:")
print(trader_consistency.head())
 
# Visualization 
sns.set(style="whitegrid")

if df['classification'].nunique() > 1:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x='classification', y='Closed PnL')
    plt.title("Trader PnL Across Market Sentiment")
    plt.xlabel("Market Sentiment")
    plt.ylabel("Closed PnL")
    plt.tight_layout()
    plt.show()
else:
    print("\nNot enough sentiment classes to generate boxplot.")
plt.savefig("pnl_by_sentiment.png", dpi=300)
