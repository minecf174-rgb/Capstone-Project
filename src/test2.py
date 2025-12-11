import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# 1. โหลดข้อมูล
file_path = r'D:\Year3\dataScince_Cap\data-sci-SDGs\cleandata\co2_data_2000_2024_with_dev_level.csv'
df = pd.read_csv(file_path)

# เตรียมข้อมูลไทย (2000-2024)
df_thai = df[(df['country'] == 'Thailand') & (df['year'] >= 2000) & (df['year'] <= 2024)].sort_values('year')

# [ปัจจัยหัวใจสำคัญ] เลือก Features ตามหลักการ Kaya Identity
kaya_features = ['gdp_per_capita', 'energy_per_gdp', 'co2_per_unit_energy']
target_col = 'co2_per_capita'

# ตรวจสอบและสร้าง column ถ้ายังไม่มี
if 'energy_per_gdp' not in df_thai.columns:
    df_thai['energy_per_gdp'] = df_thai['primary_energy_consumption'] / df_thai['gdp']
if 'co2_per_unit_energy' not in df_thai.columns:
    df_thai['co2_per_unit_energy'] = df_thai['co2'] / df_thai['primary_energy_consumption']

# เลือกเฉพาะ column ที่ใช้และจัดการค่าว่าง
data = df_thai[['year', target_col] + kaya_features].ffill().bfill()
df_model = data.copy()

# 2. Feature Engineering
look_back = 5
for col in kaya_features + [target_col]:
    # Rolling Mean
    df_model[f'{col}_roll_3'] = df_model[col].shift(1).rolling(window=3).mean()
    # Lag Features
    for i in range(1, look_back + 1):
        df_model[f'{col}_lag_{i}'] = df_model[col].shift(i)

df_model = df_model.dropna()

# แยก X (ตัวทำนาย) และ y (เป้าหมาย)
X_cols = [c for c in df_model.columns if c not in ['year', target_col]]
y_col = target_col
X = df_model[X_cols]
y = df_model[y_col]

# 3. เริ่มทำนาย (Walk-Forward Validation)
years = df_model['year'].values
predictions = []
actuals = []

print("=== เริ่มทำนายด้วยปัจจัย Kaya Identity ===")
model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=3, random_state=42)

for year in years:
    # แบ่งข้อมูล Train/Test ตามปี
    train_idx = df_model['year'] < year
    test_idx = df_model['year'] == year
    
    X_train = X[train_idx]
    y_train = y[train_idx]
    
    X_test = X[test_idx]
    y_test = y[test_idx]
    
    # ข้ามช่วงแรกที่ข้อมูลยังน้อย
    if len(X_train) < 3:
        predictions.append(np.nan)
        actuals.append(y_test.values[0])
        continue
        
    model.fit(X_train, y_train)
    pred = model.predict(X_test)[0]
    actual = y_test.values[0]
    
    predictions.append(pred)
    actuals.append(actual)

# 4. แสดงตารางเปรียบเทียบค่าจริง vs ค่าทำนาย (ส่วนที่เพิ่มเข้ามา)
comparison_df = pd.DataFrame({
    'Year': years,
    'Actual (ค่าจริง)': actuals,
    'Predicted (ค่าทำนาย)': predictions
})
# คำนวณผลต่าง
comparison_df['Diff (ผลต่าง)'] = comparison_df['Actual (ค่าจริง)'] - comparison_df['Predicted (ค่าทำนาย)']
comparison_df['Diff_Abs'] = comparison_df['Diff (ผลต่าง)'].abs()

# แสดงผลเฉพาะปีที่มีการทำนาย (ตัด NaN ออก)
print("\n=== ตารางเปรียบเทียบค่าจริง vs ค่าทำนาย ===")
print(comparison_df.dropna().round(4).to_string(index=False))

# 5. วัดผลและแสดงกราฟ
valid_idx = [i for i, p in enumerate(predictions) if not np.isnan(p)]
rmse = np.sqrt(mean_squared_error([actuals[i] for i in valid_idx], [predictions[i] for i in valid_idx]))

plt.figure(figsize=(14, 7))
# เส้นจริง
plt.plot(df_thai['year'], df_thai[target_col], 'k-', linewidth=3, alpha=0.3, label='Actual CO2')
plt.scatter(df_thai['year'], df_thai[target_col], color='black', alpha=0.3)

# เส้นทำนาย
res_df = pd.DataFrame({'year': years, 'pred': predictions}).dropna()
plt.plot(res_df['year'], res_df['pred'], color='purple', linewidth=2, marker='o', label='Model Prediction')

plt.title(f'CO2 Prediction using Kaya Factors (RMSE: {rmse:.4f})', fontsize=16)
plt.ylabel('CO2 per Capita')
plt.xlabel('Year')
plt.legend()
plt.grid(True, alpha=0.5)

# แสดง Feature Importance
plt.axes([0.65, 0.2, 0.25, 0.25]) 
pd.Series(model.feature_importances_, index=X_cols).nlargest(5).sort_values().plot(kind='barh', color='purple')
plt.title('Top 5 Important Factors')

plt.show()