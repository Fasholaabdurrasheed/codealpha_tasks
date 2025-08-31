import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('data/Unemployment in India.csv')
print(df.head(10))

# Print the actual column names to verify
# print("Column Names:", df.columns.tolist())
df.columns = df.columns.str.strip()
df.rename(columns={'Estimated Unemployment Rate (%)': 'Estimated_Unemployed'}, inplace=True)

# Analyze unemployment rate data representing unemployed people percentage.
unemployment_rate = df['Estimated_Unemployed']
print(unemployment_rate.describe())

# data cleaning
df.dropna(subset=['Estimated_Unemployed'], inplace=True)
df['Estimated_Unemployed'] = pd.to_numeric(df['Estimated_Unemployed'], errors='coerce')
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['Frequency'] = df['Frequency'].astype('category')
df['Area'] = df['Area'].astype('category')
print(df.info())

# exploration of the data
plt.figure(figsize=(12, 6))
sns.histplot(unemployment_rate, bins=30, kde=True, color='blue')
plt.title('Distribution of Estimated Unemployment Rate (%)')
plt.xlabel('Estimated Unemployment Rate (%)')
plt.ylabel('Frequency')
plt.savefig('visuals/unemployment_rate_distribution.png', dpi=300)
plt.close()


# vizualization of unemployment rate by area
plt.figure(figsize=(14, 7))
sns.boxplot(x='Area', y='Estimated_Unemployed', data=df)
plt.title('Unemployment Rate by Area')
plt.xlabel('Area')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.savefig('visuals/unemployment_rate_by_area.png', dpi=300)
plt.close()


# Time series analysis of unemployment rate over time
plt.figure(figsize=(14, 7))
sns.lineplot(x='Date', y='Estimated_Unemployed', hue='Area', data=df)
plt.title('Unemployment Rate Over Time by Area')
plt.xlabel('Date')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.legend(title='Area')
plt.savefig('visuals/uemployment_rate_over_time.png', dpi=300)
plt.close()

# Correlation analysis
correlation = df.drop(columns=['Region', 'Date', 'Frequency', 'Area'])
correlation_matrix = correlation.corr()
print("Correlation Matrix:\n", correlation_matrix)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.savefig('visuals/correlation_matrix.png', dpi=300)
plt.close()

# Identify top 5 regions with highest average unemployment rate
top_regions = df.groupby('Region')['Estimated_Unemployed'].mean().sort_values(ascending=False).head(5)
print("Top 5 Regions with Highest Average Unemployment Rate:\n", top_regions)
top_regions.plot(kind='bar', color='orange')
plt.title('Top 5 Regions with Highest Average Unemployment Rate')
plt.xlabel('Region')
plt.ylabel('Average Estimated Unemployment Rate (%)')
plt.savefig('visuals/top_5_regions_unemployment_rate.png', dpi=300)
plt.close()

# Investigate the impact of covid-19 on unemployment rates
covid_period = df[df['Date'] >= '2020-03-01']  # Assuming covid-19 impact started around March 2020
covid_period['Period'] = 'During COVID-19'
pre_covid_period = df[df['Date'] < '2020-03-01']
pre_covid_period['Period'] = 'Pre COVID-19'
combined = pd.concat([covid_period, pre_covid_period]) 
plt.figure(figsize=(14, 7))
sns.lineplot(x='Date', y='Estimated_Unemployed', data=covid_period, label='During COVID-19')
sns.lineplot(x='Date', y='Estimated_Unemployed', data=pre_covid_period, linestyle='--', label='Pre COVID-19')
plt.title('Impact of COVID-19 on Unemployment Rate by Area')
plt.xlabel('Date')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.legend(title='Area')
plt.savefig('visuals/covid_impact_unemployment_rate.png', dpi=300)
plt.close()

plt.figure(figsize=(14, 7))
sns.lineplot(x='Date', y='Estimated_Unemployed', hue='Area', data=combined, style='Period')
plt.title('Unemployment Rate Over Time by Area (Pre and During COVID-19)')
plt.xlabel('Date')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.legend(title='Area and Period')
plt.savefig('visuals/unemployment_rate_covid_impact.png', dpi=300)
plt.close()

# Identify key patterns or seansoal trends in the data
df['Month'] = df['Date'].dt.month
monthly_trends = df.groupby('Month')['Estimated_Unemployed'].mean()
plt.figure(figsize=(12, 6))
monthly_trends.plot(kind='line', marker='o', color='green')
plt.title('Average Monthly Unemployment Rate')
plt.xlabel('Month')
plt.ylabel('Average Estimated Unemployment Rate (%)')
plt.xticks(np.arange(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct',  'Nov', 'Dec'])
plt.grid()
plt.savefig('visuals/average_monthly_unemployment_rate.png', dpi=300)
plt.close()

# Present insights that could inform economic or social policy
insights = """
1. The average unemployment rate in India is around {:.2f}%, with significant variations across different regions and areas.
2. Urban areas tend to have higher unemployment rates compared to rural areas.
3. The COVID-19 pandemic has had a noticeable impact on unemployment rates, with spikes observed.
"""

# investigation of seasonal trends
print(insights.format(unemployment_rate.mean()))
print("Seasonal Trends:\n", monthly_trends)

