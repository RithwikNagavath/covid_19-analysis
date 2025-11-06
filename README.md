import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Step 1: Create a sample COVID-19 dataset ---
data = {
    'date': pd.date_range(start='2020-01-01', periods=60),
    'country': ['India'] * 60,
    'new_cases': np.random.randint(100, 5000, 60),
    'new_deaths': np.random.randint(0, 100, 60)
}
df = pd.DataFrame(data)
df['total_cases'] = df['new_cases'].cumsum()
df['total_deaths'] = df['new_deaths'].cumsum()

# --- Step 2: Data cleaning ---
df['date'] = pd.to_datetime(df['date'])
df.fillna(0, inplace=True)

# --- Step 3: Basic analysis ---
avg_cases = df['new_cases'].mean()
max_cases = df['new_cases'].max()
print("========== COVID-19 DATA SUMMARY ==========")
print(f"Average daily new cases: {avg_cases:.2f}")
print(f"Maximum daily new cases: {max_cases}")
print("===========================================")

# --- Step 4: Calculate 7-day moving average using NumPy ---
window_size = 7
df['moving_avg'] = np.convolve(df['new_cases'], np.ones(window_size)/window_size, mode='same')

# --- Step 5: Plot daily new cases and 7-day moving average ---
plt.figure(figsize=(10,6))
plt.plot(df['date'], df['new_cases'], label='Daily New Cases', color='blue')
plt.plot(df['date'], df['moving_avg'], label='7-Day Moving Avg', color='red', linewidth=2)
plt.title('COVID-19 Trend Analysis (India)')
plt.xlabel('Date')
plt.ylabel('Number of Cases')
plt.legend()
plt.grid(True)
plt.savefig("trend_analysis.png")  # Save the plot as image
plt.show()

# --- Step 6: Compare total cases for multiple countries (simulated) ---
countries = ['India', 'USA', 'Brazil']
plt.figure(figsize=(10,6))
for country in countries:
    data = pd.DataFrame({
        'date': pd.date_range(start='2020-01-01', periods=60),
        'total_cases': np.cumsum(np.random.randint(0, 5000, 60))
    })
    plt.plot(data['date'], data['total_cases'], label=country)
plt.title('Total COVID-19 Cases Comparison')
plt.xlabel('Date')
plt.ylabel('Total Cases')
plt.legend()
plt.grid(True)
plt.savefig("country_comparison.png")  # Save this plot as image
plt.show()

print("✅ Graphs saved as 'trend_analysis.png' and 'country_comparison.png'")
