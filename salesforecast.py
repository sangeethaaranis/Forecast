#%%
import pandas as pd
from prophet import Prophet

data = pd.read_csv('dataset.csv')

data.head()

# %%
data.describe()

# %%
print(data.dtypes)

#%%
data['date'] = pd.to_datetime(data['Time Date'])

#%%
data.drop(['Product','Store','Time Date'],axis =1, inplace = True)

#%%
data.columns = ['y','ds']

# %%
m = Prophet(interval_width=0.95, daily_seasonality= True)
model = m.fit(data)

#%%
future = m.make_future_dataframe(periods=100,
                               freq='D')

#%%
forecast = m.predict(future)
forecast.head()

#%%
forecast.tail()

#%%
forecast[['ds','yhat']]

#%%
plot1 = m.plot(forecast)

#%%
plot2 = m.plot_components(forecast)
