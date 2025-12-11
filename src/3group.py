import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# 1. การเตรียมข้อมูล (Data Preparation)
# ==========================================
file_path = r'D:\Year3\dataScince_Cap\data-sci-SDGs\cleandata\co2_data_2000_2024_with_dev_level.csv'
df = pd.read_csv(file_path)

# กำหนดคอลัมน์กลุ่มประเทศ
dev_col = 'dev_level'
if dev_col not in df.columns:
    # ตรวจสอบชื่อคอลัมน์สำรองถ้าไม่เจอชื่อแรก
    if 'development_level' in df.columns:
        dev_col = 'development_level'
    else:
        dev_col = df.columns[-1]

# สร้าง Kaya Factors (Features)
if 'energy_per_capita' not in df.columns:
    df['energy_per_capita'] = df['primary_energy_consumption'] / df['gdp']
if 'co2_per_unit_energy' not in df.columns:
    df['co2_per_unit_energy'] = df['co2'] / df['primary_energy_consumption']
if 'gdp_per_capita' not in df.columns:
    df['gdp_per_capita'] = df['gdp'] / df['population']

kaya_features = ['gdp_per_capita', 'energy_per_capita', 'co2_per_unit_energy']
target_col = 'co2_per_capita'

# กรองข้อมูลปี 2000-2024 และหาค่าเฉลี่ยรายกลุ่ม
df_filtered = df[(df['year'] >= 2000) & (df['year'] <= 2024)]
df_grouped = df_filtered.groupby([dev_col, 'year'])[[target_col] + kaya_features].mean().reset_index()

# ==========================================
# 2. การกำหนดค่า Model (Configuration)
# ==========================================
groups = ['Developed', 'Developing', 'No-Develop']
colors = {'Developed': 'blue', 'Developing': 'orange', 'No-Develop': 'green'}

# Hyperparameters ที่จูนมาแล้วสำหรับแต่ละกลุ่ม
best_params = {
    'Developed':  {'learning_rate': 0.1,  'max_depth': 3, 'n_estimators': 300},
    'Developing': {'learning_rate': 0.01, 'max_depth': 5, 'n_estimators': 100},
    'No-Develop': {'learning_rate': 0.01, 'max_depth': 5, 'n_estimators': 500}
}

# ตัวแปรสำหรับเก็บค่าจริงและค่าพยากรณ์ทั้งหมด (เพื่อคำนวณ R2 รวม)
all_actuals = []
all_preds = []

plt.figure(figsize=(14, 8))

# ==========================================
# 3. เริ่มกระบวนการ Training & Testing
# ==========================================
for group in groups:
    # ดึงข้อมูลและเรียงตามปี
    group_data = df_grouped[df_grouped[dev_col] == group].sort_values('year').copy()
    
    if group_data.empty:
        print(f"Skipping {group}: No data found.")
        continue

    # [Imputation] เติมข้อมูล Features ปี 2023-2024 ด้วยค่าล่าสุด (Forward Fill)
    # เพื่อให้มี Input สำหรับทำนายปีท้ายๆ ได้
    group_data[kaya_features] = group_data[kaya_features].ffill()

    # Feature Engineering: สร้าง Lag และ Rolling Features
    df_model = group_data.copy()
    look_back = 5
    for col in kaya_features + [target_col]:
        df_model[f'{col}_roll_3'] = df_model[col].shift(1).rolling(window=3).mean()
        for i in range(1, look_back + 1):
            df_model[f'{col}_lag_{i}'] = df_model[col].shift(i)
            
    # ตัดแถวแรกๆ ที่เกิด NaN จากการทำ Lag
    df_model = df_model.dropna()
    
    if len(df_model) < 5: 
        print(f"Skipping {group}: Not enough data for lag features.")
        continue
    
    # กำหนด Features (X) และ Target (y)
    X_cols = [c for c in df_model.columns if 'lag' in c or 'roll' in c]
    X = df_model[X_cols]
    y = df_model[target_col]
    years = df_model['year'].values
    
    # ดึง Hyperparameters ของกลุ่มนั้นๆ
    params = best_params.get(group, {'n_estimators': 500, 'learning_rate': 0.05, 'max_depth': 3})
    
    # สร้างโมเดล
    model = XGBRegressor(random_state=42, **params)
    
    # Walk-Forward Validation Loop
    preds = []
    actuals = []
    
    for i in range(len(years)):
        # ต้องมีข้อมูลสอนอย่างน้อย 5 ปี (สมมติ)
        if i < 5:
            preds.append(np.nan)
            actuals.append(y.iloc[i])
            continue
            
        # แบ่ง Train/Test ตามเวลา (Past -> Future)
        X_train = X.iloc[:i]
        y_train = y.iloc[:i]
        X_test = X.iloc[[i]]
        
        # Train และ Predict
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]
        
        preds.append(pred)
        actuals.append(y.iloc[i])
        
        # เก็บลงตัวแปร Global เพื่อคำนวณ R2 รวม
        all_actuals.append(y.iloc[i])
        all_preds.append(pred)
    
    # ==========================================
    # 4. แสดงผลลัพธ์รายกลุ่ม
    # ==========================================
    # กรอง NaN ออกก่อนคำนวณ Metrics
    valid_indices = ~np.isnan(preds)
    clean_preds = np.array(preds)[valid_indices]
    clean_actuals = np.array(actuals)[valid_indices]
    
    print(f"\n--- Group: {group} ---")
    if len(clean_preds) > 0:
        r2 = r2_score(clean_actuals, clean_preds)
        mse = mean_squared_error(clean_actuals, clean_preds)
        print(f"  R2 Score: {r2:.4f}")
        print(f"  MSE: {mse:.6f}")
        
        # แสดงค่าพยากรณ์ปีล่าสุด
        print(f"  Predictions (2021-2024):")
        for yr, pr, act in zip(years, preds, actuals):
            if yr >= 2021:
                print(f"    Year {yr}: Actual={act:.4f}, Predicted={pr:.4f}")
    else:
        print("  No predictions made.")

    # Plot กราฟแยกตามสี
    color = colors.get(group, 'black')
    plt.plot(years, actuals, label=f'{group} (Actual)', color=color, linestyle='-', linewidth=2, alpha=0.5)
    plt.plot(years, preds, label=f'{group} (Predicted)', color=color, linestyle='--', linewidth=2, marker='.')

# ==========================================
# 5. สรุปผลภาพรวม (Overall Metrics)
# ==========================================
print("\n" + "="*40)
print("OVERALL MODEL PERFORMANCE")
print("="*40)
if all_actuals:
    total_r2 = r2_score(all_actuals, all_preds)
    total_mse = mean_squared_error(all_actuals, all_preds)
    print(f"Total R2 Score (All Groups Combined): {total_r2:.4f}")
    print(f"Total MSE (All Groups Combined): {total_mse:.6f}")
else:
    print("No overall predictions generated.")

plt.title('CO2 Trends & Prediction (Using Walk-Forward XGBoost)')
plt.xlabel('Year')
plt.ylabel('CO2 per Capita (Average)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()