import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. โหลดข้อมูล
file_path = r'D:\Year3\dataScince_Cap\data-sci-SDGs\cleandata\co2_data_2000_2024_with_dev_level.csv'
df = pd.read_csv(file_path)

# กำหนดคอลัมน์ Dev Level
dev_col = 'dev_level'
if dev_col not in df.columns:
    if 'development_level' in df.columns:
        dev_col = 'development_level'
    else:
        dev_col = df.columns[-1]

# คำนวณ Kaya Factors พื้นฐาน
if 'energy_per_gdp' not in df.columns:
    df['energy_per_gdp'] = df['primary_energy_consumption'] / df['gdp']
if 'co2_per_unit_energy' not in df.columns:
    df['co2_per_unit_energy'] = df['co2'] / df['primary_energy_consumption']

# 10 Features
features_10 = [
    'gdp_per_capita', 'energy_per_gdp', 'co2_per_unit_energy', 
    'coal_co2_per_capita', 'oil_co2_per_capita', 'gas_co2_per_capita', 'cement_co2_per_capita',
    'flaring_co2_per_capita', 
    'population', 
    'co2_growth_prct' 
]
target_col = 'co2_per_capita'

# 2. หาค่าเฉลี่ยรายปี ของแต่ละกลุ่ม
df_filtered = df[(df['year'] >= 2000) & (df['year'] <= 2024)]
df_grouped = df_filtered.groupby([dev_col, 'year'])[[target_col] + features_10].mean().reset_index()

groups = ['Developed', 'Developing', 'No-Develop']

print("=========================================================================")
print("   ผลการทำนาย CO2 (2021-2024) - แก้ไขข้อมูลปีท้ายขาดหาย (Force Predict)   ")
print("=========================================================================")

for group in groups:
    group_data = df_grouped[df_grouped[dev_col] == group].sort_values('year').copy()
    
    if group_data.empty: continue

    # --- [จุดแก้ไขสำคัญ] เติมข้อมูลที่ขาดด้วยค่าปีก่อนหน้า (ffill) ---
    # แทนที่จะ dropna() ทิ้ง เราจะ ffill() เพื่อให้มีข้อมูลปี 2023-2024 ให้ทำนาย
    df_model = group_data.ffill() 
    
    # Feature Engineering
    look_back = 5
    cols_to_lag = [target_col] + features_10
    for col in cols_to_lag:
        df_model[f'{col}_roll_3'] = df_model[col].shift(1).rolling(window=3).mean()
        for i in range(1, look_back + 1):
            df_model[f'{col}_lag_{i}'] = df_model[col].shift(i)
    
    # Drop เฉพาะปีแรกๆ ที่ไม่มี Lag จริงๆ
    df_model = df_model.dropna()
    
    if len(df_model) < 5: continue

    X_cols = [c for c in df_model.columns if 'lag' in c or 'roll' in c]
    X = df_model[X_cols]
    y = df_model[target_col]
    years = df_model['year'].values
    
    # Walk-Forward Prediction
    preds = []
    actuals = []
    pred_years = []
    
    model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=3, random_state=42)
    
    for i in range(len(years)):
        current_year = years[i]
        
        if current_year < 2021:
            if i >= 5: 
                X_train = X.iloc[:i]
                y_train = y.iloc[:i]
                model.fit(X_train, y_train)
            continue
            
        X_train = X.iloc[:i]
        y_train = y.iloc[:i]
        X_test = X.iloc[[i]]
        
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]
        
        preds.append(pred)
        actuals.append(y.iloc[i])
        pred_years.append(current_year)
        
    # สร้างตาราง
    res_df = pd.DataFrame({
        'Year': pred_years,
        'Actual (Imputed)': actuals, # ระบุว่าเป็นค่าที่อาจถูกเติมเต็มมา
        'Predicted': preds
    })
    res_df['Diff'] = res_df['Actual (Imputed)'] - res_df['Predicted']
    
    if not res_df.empty:
        # คำนวณ Error เฉพาะปีที่มีค่าจริง (สมมติว่า 2021-2022 แม่นยำ)
        # แต่แสดงผลครบทุกปี
        print(f"\n>>> กลุ่ม: {group}")
        print(res_df.round(4).to_string(index=False))