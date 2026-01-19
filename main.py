import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("C:\\Users\\123\Documents\\patient.csv")
df.head()
df.info()
df.isnull().sum()

df['age'] = 2020 - df['birth_year']

df['confirmed_date'] = pd.to_datetime(df['confirmed_date'])
df['released_date'] = pd.to_datetime(df['released_date'])

df['recovery_days'] = (df['released_date'] - df['confirmed_date']).dt.days
recovered_df = df[df['state'] == 'released']

#Gender Distribution of Confirmed Cases
sns.countplot(x='sex', data=df)
plt.title("Gender Distribution of Confirmed Cases")
plt.show()

#Age Distribution of Infected Patients
sns.histplot(df['age'], bins=20, kde=True)
plt.title("Age Distribution of Infected Patients")
plt.show()

#Top Infection Sources
sns.countplot(y='infection_reason', data=df, order=df['infection_reason'].value_counts().index)
plt.title("Top Infection Sources")
plt.show()

#Recovery Time Distribution
sns.histplot(recovered_df['recovery_days'], bins=20, kde=True)
plt.title("Recovery Time Distribution")
plt.show()

#Regional Case Outcomes
region_cases = df.groupby(['region', 'state']).size().unstack()
region_cases.plot(kind='bar', stacked=True, figsize=(10,6))
plt.title("Regional Case Outcomes")
plt.show()

#factor influencing recovery
recovered_df[['age', 'contact_number', 'infection_order', 'recovery_days']].corr()


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

X = recovered_df[['age', 'contact_number', 'infection_order']].fillna(0)
y = recovered_df['recovery_days']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2_score(y_test, y_pred)

