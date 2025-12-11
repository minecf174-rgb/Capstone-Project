import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. โหลดข้อมูล
file_path = r'D:\Year3\dataScince_Cap\data-sci-SDGs\cleandata\co2_data_2000_2024_with_dev_level.csv'
df = pd.read_csv(file_path)

# กำหนดคอลัมน์กลุ่มประเทศ
dev_col = 'dev_level' 
if dev_col not in df.columns:
    if 'development_level' in df.columns:
        dev_col = 'development_level'
    else:
        dev_col = df.columns[-1]

# สร้าง Kaya Factors
if 'energy_per_gdp' not in df.columns:
    df['energy_per_gdp'] = df['primary_energy_consumption'] / df['gdp']
if 'co2_per_unit_energy' not in df.columns:
    df['co2_per_unit_energy'] = df['co2'] / df['primary_energy_consumption']

kaya_features = ['gdp_per_capita', 'energy_per_gdp', 'co2_per_unit_energy']
target_col = 'co2_per_capita'

# 2. หาค่าเฉลี่ยรายปี ของแต่ละกลุ่ม
df_filtered = df[(df['year'] >= 2000) & (df['year'] <= 2024)]
df_grouped = df_filtered.groupby([dev_col, 'year'])[[target_col] + kaya_features].mean().reset_index()

# 3. วนลูปทำนายทีละกลุ่ม
groups = ['Developed', 'Developing', 'No-Develop']
colors = {'Developed': 'blue', 'Developing': 'orange', 'No-Develop': 'green'}

print("==================================================================")
print("   ผลการทำนาย CO2 (2021-2024) ด้วย XGBoost แยกรายกลุ่ม   ")
print("==================================================================")

plt.figure(figsize=(14, 8))

for group in groups:
    # เตรียมข้อมูล
    group_data = df_grouped[df_grouped[dev_col] == group].sort_values('year').copy()
    
    # Feature Engineering
    df_model = group_data.copy()
    look_back = 2
    for col in kaya_features + [target_col]:
        df_model[f'{col}_roll_3'] = df_model[col].shift(1).rolling(window=3).mean()
        for i in range(1, look_back + 1):
            df_model[f'{col}_lag_{i}'] = df_model[col].shift(i)
            
    df_model = df_model.dropna()
    
    if len(df_model) < 5: continue

    X_cols = [c for c in df_model.columns if 'lag' in c or 'roll' in c]
    X = df_model[X_cols]
    y = df_model[target_col]
    years = df_model['year'].values
    
    # ตัวแปรเก็บผลลัพธ์เพื่อสร้างตาราง
    pred_results = {'Year': [], 'Actual': [], 'Predicted': []}
    
    # ตัวแปรเก็บผลลัพธ์เพื่อพล็อตกราฟ (ทั้งเส้น)
    plot_years = []
    plot_preds = []
    plot_actuals = []
    
    # Model
    model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=3, random_state=42)
    
    # Walk-Forward Prediction Loop
    for i in range(len(years)):
        current_year = years[i]
        
        # ต้องมีข้อมูล Train อย่างน้อย 5 ปี
        if i < 5:
            plot_years.append(current_year)
            plot_actuals.append(y.iloc[i])
            plot_preds.append(np.nan)
            continue
            
        # Train: ใช้ข้อมูลอดีตทั้งหมดก่อนปีปัจจุบัน
        X_train = X.iloc[:i]
        y_train = y.iloc[:i]
        # Test: ปีปัจจุบัน
        X_test = X.iloc[[i]]
        
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]
        actual = y.iloc[i]
        
        # เก็บข้อมูลกราฟ
        plot_years.append(current_year)
        plot_actuals.append(actual)
        plot_preds.append(pred)
        
        # เก็บข้อมูลตาราง (เฉพาะปี 2021-2024)
        if current_year >= 2021:
            pred_results['Year'].append(current_year)
            pred_results['Actual'].append(actual)
            pred_results['Predicted'].append(pred)

    # แสดงผลตารางตัวเลข (Print Output)
    res_df = pd.DataFrame(pred_results)
    res_df['Diff'] = res_df['Actual'] - res_df['Predicted']
    
    if not res_df.empty:
        rmse = np.sqrt(mean_squared_error(res_df['Actual'], res_df['Predicted']))
        mae = mean_absolute_error(res_df['Actual'], res_df['Predicted'])
        
        print(f"\n>>> กลุ่ม: {group}")
        print(res_df.round(4).to_string(index=False))
        print(f"---------------------------------------")
        print(f"ความแม่นยำ (2021-2024): RMSE = {rmse:.4f} | MAE = {mae:.4f}")
        print(f"---------------------------------------")

    # พล็อตกราฟ
    color = colors.get(group, 'black')
    plt.plot(plot_years, plot_actuals, label=f'{group} (Actual)', color=color, linestyle='-', linewidth=2, alpha=0.5)
    plt.plot(plot_years, plot_preds, label=f'{group} (Predicted)', color=color, linestyle='--', linewidth=2, marker='.')

plt.title('CO2 Trends & Prediction by Development Level (XGBoost Walk-Forward)')
plt.xlabel('Year')
plt.ylabel('CO2 per Capita (Average)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()