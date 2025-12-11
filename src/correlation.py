import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. โหลดข้อมูล
file_path = r'D:\Year3\dataScince_Cap\data-sci-SDGs\cleandata\co2_data_2000_2024_with_dev_level.csv' # เปลี่ยนชื่อไฟล์ตามที่คุณใช้
df = pd.read_csv(file_path)

# Cleanup ชื่อคอลัมน์ (ลบช่องว่างหัวท้าย)
df.columns = df.columns.str.strip()

# 2. เลือกคอลัมน์ที่ต้องการหา Correlation
# แนะนำให้เลือกเฉพาะตัวแปรสำคัญ เพื่อไม่ให้ตารางใหญ่จนอ่านยาก
cols_of_interest = [
    'co2', 'gdp', 'population', 'primary_energy_consumption',
    'co2_per_capita', 'gdp_per_capita', 'energy_per_capita', 
    'co2_per_unit_energy', 'coal_co2', 'oil_co2', 'gas_co2'
]

# ตรวจสอบว่าคอลัมน์มีอยู่จริงในไฟล์หรือไม่ (กัน Error)
existing_cols = [c for c in cols_of_interest if c in df.columns]

# 3. กรองข้อมูลเฉพาะปีที่สนใจ (เช่น 2000-2022)
df_filtered = df[(df['year'] >= 2000) & (df['year'] <= 2022)][existing_cols]

# 4. คำนวณ Correlation Matrix
corr_matrix = df_filtered.corr()

# 5. สร้างกราฟ Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(
    corr_matrix, 
    annot=True,       # แสดงตัวเลขในช่อง
    cmap='coolwarm',  # โทนสี (แดง=บวก, น้ำเงิน=ลบ)
    fmt=".2f",        # ทศนิยม 2 ตำแหน่ง
    linewidths=0.5,   # เส้นขอบช่อง
    vmin=-1, vmax=1   # กำหนดค่าต่ำสุด-สูงสุดของสี
)

plt.title('Correlation Matrix of Key CO2 Features (2000-2022)')
plt.tight_layout()
plt.show()