import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

pd.set_option('display.max_columns', None)

def extract_date_info(df):
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week
    df['Day'] = df['Date'].dt.day
    df['IsHoliday'] = df['IsHoliday'].astype(int)
    return df



train=pd.read_csv('train.csv')
features=pd.read_csv('features.csv')
store=pd.read_csv('stores.csv')

data = train.merge(store, on='Store', how='left')
data = data.merge(features, on=['Store', 'Date', 'IsHoliday'], how='left')

data['Date'] = pd.to_datetime(data['Date'])
data = data.sort_values(['Store', 'Dept', 'Date'])

data = extract_date_info(data)

data['Sales_Lag_1'] = data.groupby(['Store', 'Dept'])['Weekly_Sales'].shift(1)
data['Sales_Lag_52'] = data.groupby(['Store', 'Dept'])['Weekly_Sales'].shift(52)

data['Rolling_Mean_4'] = data.groupby(['Store', 'Dept'])['Weekly_Sales'].transform(lambda x: x.shift(1).rolling(window=4).mean())

data = data.dropna()

# print(data.head())

type_mapping = {'A': 1, 'B': 2, 'C': 3}
data['Type'] = data['Type'].map(type_mapping)

features_list = ['Store', 'Dept', 'IsHoliday', 'Size', 'Temperature', 'Fuel_Price', 
                 'CPI', 'Unemployment', 'Type', 'Year', 'Month', 'Week', 
                 'Sales_Lag_1', 'Sales_Lag_52', 'Rolling_Mean_4']
target = 'Weekly_Sales'

train_data = data[data['Date'] < '2012-02-01']
test_data = data[data['Date'] >= '2012-02-01']

X_train = train_data[features_list]
y_train = train_data[target]
X_test = test_data[features_list]
y_test = test_data[target]

md= RandomForestRegressor(n_estimators=150,n_jobs=-1,random_state=42)
md.fit(X_train,y_train)

y_pred=md.predict(X_test)
rmse=np.sqrt(mean_squared_error(y_test,y_pred))
# print(rmse)

mape = mean_absolute_percentage_error(y_test,y_pred)
# print(mape)

subset_indices = (X_test['Store'] == 1) & (X_test['Dept'] == 1)

plt.figure(figsize=(12, 6))
plt.plot(test_data[subset_indices]['Date'], y_test[subset_indices], label='Actual Sales')
plt.plot(test_data[subset_indices]['Date'], y_pred[subset_indices], label='Predicted Sales', linestyle='--')
plt.title("Store 1 Dept 1: Sales Forecast")
plt.legend()
plt.show()

