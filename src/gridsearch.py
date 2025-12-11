import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# 1. โหลดข้อมูล
file_path = r'D:\Year3\dataScince_Cap\data-sci-SDGs\cleandata\co2_data_2000_2024_with_dev_level.csv'
df = pd.read_csv(file_path)

# กำหนดคอลัมน์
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

# 2. เตรียมข้อมูลรายกลุ่ม
df_filtered = df[(df['year'] >= 2000) & (df['year'] <= 2024)]
df_grouped = df_filtered.groupby([dev_col, 'year'])[[target_col] + kaya_features].mean().reset_index()

groups = ['Developed', 'Developing', 'No-Develop']

# 3. กำหนด Grid ที่ต้องการค้นหา
# (ปรับเพิ่มลดได้ตามความแรงเครื่องคอมพิวเตอร์)
param_grid = {
    'n_estimators': [100, 300, 500, 700],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 0.8, 1.0],        # สุ่มแถวข้อมูลมาเทรน
    'colsample_bytree': [0.7, 0.8, 1.0]  # สุ่มคอลัมน์มาเทรน
}

print("=== เริ่มค้นหา Hyperparameter ที่ดีที่สุด (Grid Search) ===")

for group in groups:
    print(f"\nกำลังประมวลผลกลุ่ม: {group}...")
    
    group_data = df_grouped[df_grouped[dev_col] == group].sort_values('year').copy()
    if len(group_data) < 15: continue # ข้ามถ้าข้อมูลน้อยเกินไป

    # Feature Engineering
    df_model = group_data.copy()
    look_back = 2
    for col in kaya_features + [target_col]:
        df_model[f'{col}_roll_3'] = df_model[col].shift(1).rolling(window=3).mean()
        for i in range(1, look_back + 1):
            df_model[f'{col}_lag_{i}'] = df_model[col].shift(i)
    
    df_model = df_model.dropna()
    
    X = df_model.drop(columns=[dev_col, 'year', target_col] + kaya_features)
    y = df_model[target_col]
    
    # ใช้ TimeSeriesSplit เพื่อแบ่ง Train/Test ตามเวลา (ไม่สุ่มมั่ว)
    tscv = TimeSeriesSplit(n_splits=3)
    
    model = XGBRegressor(random_state=42)
    
    # เริ่มค้นหา
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=tscv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1, # ใช้ทุก CPU Core
        verbose=1
    )
    
    grid_search.fit(X, y)
    
    print(f"✅ Best Params for {group}:")
    print(grid_search.best_params_)
    print(f"✅ Best RMSE Score: {-grid_search.best_score_:.4f}")