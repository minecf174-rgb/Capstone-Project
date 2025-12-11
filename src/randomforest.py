import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# 1. โหลดข้อมูล
file_path = r'D:\Year3\dataScince_Cap\data-sci-SDGs\cleandata\co2_data_2000_2024_with_dev_level.csv'
df = pd.read_csv(file_path)

# กำหนดคอลัมน์กลุ่มประเทศ
dev_col = 'dev_level' # หรือ 'development_level' ตามชื่อในไฟล์จริง

# สร้าง Kaya Factors
if 'energy_per_gdp' not in df.columns:
    df['energy_per_gdp'] = df['primary_energy_consumption'] / df['gdp']
if 'co2_per_unit_energy' not in df.columns:
    df['co2_per_unit_energy'] = df['co2'] / df['primary_energy_consumption']

kaya_features = ['gdp_per_capita', 'energy_per_capita', 'co2_per_unit_energy']
target_col = 'co2_per_capita'

# 2. หาค่าเฉลี่ยรายปี ของแต่ละกลุ่ม (Group Aggregation)
df_filtered = df[(df['year'] >= 2000) & (df['year'] <= 2024)]
df_grouped = df_filtered.groupby([dev_col, 'year'])[[target_col] + kaya_features].mean().reset_index()

# 3. วนลูปทำนายทีละกลุ่ม
groups = ['Developed', 'Developing', 'No-Develop']
colors = {'Developed': 'blue', 'Developing': 'orange', 'No-Develop': 'green'}

plt.figure(figsize=(14, 8))

for group in groups:
    # ดึงข้อมูลเฉพาะกลุ่ม
    group_data = df_grouped[df_grouped[dev_col] == group].sort_values('year').copy()
    
    # Feature Engineering (Lag & Rolling)
    df_model = group_data.copy()
    look_back = 2
    for col in kaya_features + [target_col]:
        df_model[f'{col}_roll_3'] = df_model[col].shift(1).rolling(window=3).mean()
        for i in range(1, look_back + 1):
            df_model[f'{col}_lag_{i}'] = df_model[col].shift(i)
            
    df_model = df_model.dropna()
    
    # เตรียมข้อมูลเข้าโมเดล
    X_cols = [c for c in df_model.columns if 'lag' in c or 'roll' in c]
    X = df_model[X_cols]
    y = df_model[target_col]
    years = df_model['year'].values
    
    # Walk-Forward Prediction
    preds = []
    actuals = []
    model = RandomForestRegressor(n_estimators=500, max_depth=3, random_state=42)
    
    for i in range(len(years)):
        # ต้องมีข้อมูล Train อย่างน้อย 5 ปีถึงจะเริ่มทาย
        if i < 5:
            preds.append(np.nan)
            actuals.append(y.iloc[i])
            continue
            
        # Train: อดีตทั้งหมดก่อนปีปัจจุบัน
        X_train = X.iloc[:i]
        y_train = y.iloc[:i]
        # Test: ปีปัจจุบัน
        X_test = X.iloc[[i]]
        
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]
        
        preds.append(pred)
        actuals.append(y.iloc[i])
    
    # พล็อตกราฟ (2 เส้นต่อกลุ่ม)
    color = colors.get(group, 'black')
    
    # เส้นจริง (Solid)
    plt.plot(years, actuals, label=f'{group} (Actual)', color=color, linestyle='-', linewidth=2, alpha=0.5)
    
    # เส้นทำนาย (Dashed)
    plt.plot(years, preds, label=f'{group} (Predicted)', color=color, linestyle='--', linewidth=2, marker='.')

plt.title('CO2 Trends & Prediction by Development Level (Average)')
plt.xlabel('Year')
plt.ylabel('CO2 per Capita (Average)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()