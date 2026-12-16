import io
import os
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Domestic Trade ML Comparison",
    layout="wide",
)

st.title("Domestic Trade Statistics — Model Performance Comparison")

CSV_FILENAME = "Domestic_Trade_Statistics_80pct_v2.csv"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, CSV_FILENAME)

EMBEDDED_CSV = """Trade ID,Year,Quarter,Origin Region,Destination Region,Mode of Transport,Commodity Category,Quantity (MT),Value (USD)
DTS-2024-001,2024,Q1,National Capital Region,Central Visayas,Coastwise / Maritime,Food & Live Animals,14250.5,1850000
DTS-2024-002,2024,Q1,Central Luzon,Western Visayas,Coastwise / Maritime,Manufactured Goods,8100.0,2400000
DTS-2024-003,2024,Q1,Northern Mindanao,National Capital Region,Coastwise / Maritime,Agricultural Raw Materials,22400.75,3120000
DTS-2024-004,2024,Q1,CALABARZON,Davao Region,Air Freight,Machinery & Transport Equipment,450.25,4890000
DTS-2024-005,2024,Q2,Central Visayas,Northern Mindanao,Coastwise / Maritime,Mineral Fuels & Lubricants,31000.0,5600000
DTS-2024-006,2024,Q2,Western Visayas,National Capital Region,Coastwise / Maritime,Food & Live Animals,18900.0,2210000
DTS-2024-007,2024,Q2,National Capital Region,Central Luzon,Overland / Road,Chemicals & Related Products,12350.8,1450000
DTS-2024-008,2024,Q2,Davao Region,Central Visayas,Coastwise / Maritime,Agricultural Raw Materials,19800.0,2780000
DTS-2024-009,2024,Q3,Central Luzon,CALABARZON,Overland / Road,Manufactured Goods,25600.0,6100000
DTS-2024-010,2024,Q3,Northern Mindanao,Western Visayas,Coastwise / Maritime,Food & Live Animals,11400.3,1320000
DTS-2024-011,2024,Q3,Western Visayas,Central Visayas,Coastwise / Maritime,Food & Live Animals,16500.0,1950000
DTS-2024-012,2024,Q3,National Capital Region,Davao Region,Air Freight,Machinery & Transport Equipment,580.4,5200000
DTS-2024-013,2024,Q4,CALABARZON,Central Luzon,Overland / Road,Chemicals & Related Products,14200.0,1680000
DTS-2024-014,2024,Q4,Central Visayas,National Capital Region,Coastwise / Maritime,Manufactured Goods,9800.0,2850000
DTS-2024-015,2024,Q4,Davao Region,Northern Mindanao,Overland / Road,Agricultural Raw Materials,21000.0,3100000
DTS-2024-016,2024,Q4,Northern Mindanao,Central Visayas,Coastwise / Maritime,Mineral Fuels & Lubricants,28500.0,5100000
DTS-2024-017,2024,Q4,National Capital Region,Western Visayas,Air Freight,Miscellaneous Manufactured Articles,310.5,2450000
DTS-2024-018,2024,Q4,Central Luzon,National Capital Region,Overland / Road,Food & Live Animals,23100.0,2650000
DTS-2025-001,2025,Q1,National Capital Region,Central Visayas,Coastwise / Maritime,Food & Live Animals,15100.0,1980000
DTS-2025-002,2025,Q1,Central Luzon,Western Visayas,Coastwise / Maritime,Manufactured Goods,8900.0,2620000
DTS-2025-003,2025,Q1,Northern Mindanao,National Capital Region,Coastwise / Maritime,Agricultural Raw Materials,23800.0,3350000
DTS-2025-004,2025,Q1,CALABARZON,Davao Region,Air Freight,Machinery & Transport Equipment,490.0,5150000
DTS-2025-005,2025,Q1,Central Visayas,Northern Mindanao,Coastwise / Maritime,Mineral Fuels & Lubricants,32500.0,5850000
DTS-2025-006,2025,Q1,Western Visayas,National Capital Region,Coastwise / Maritime,Beverages & Tobacco,12400.0,1750000
DTS-2025-007,2025,Q1,Davao Region,Central Luzon,Coastwise / Maritime,Crude Materials Inedible,17600.0,2100000
DTS-2024-019,2024,Q1,Central Visayas,National Capital Region,Coastwise / Maritime,Food & Live Animals,14998.06,1930000
DTS-2024-020,2024,Q1,Western Visayas,Central Visayas,Coastwise / Maritime,Manufactured Goods,19432.51,5750000
DTS-2024-021,2024,Q1,National Capital Region,CALABARZON,Coastwise / Maritime,Agricultural Raw Materials,19752.73,2810000
DTS-2024-022,2024,Q1,Davao Region,Northern Mindanao,Air Freight,Machinery & Transport Equipment,648.46,5680000
DTS-2024-023,2024,Q1,Northern Mindanao,Western Visayas,Coastwise / Maritime,Mineral Fuels & Lubricants,27988.24,5220000
DTS-2024-024,2024,Q1,CALABARZON,Davao Region,Overland / Road,Chemicals & Related Products,10847.2,1380000
DTS-2024-025,2024,Q1,Central Luzon,Central Visayas,Air Freight,Miscellaneous Manufactured Articles,374.42,2760000
DTS-2024-026,2024,Q2,National Capital Region,Western Visayas,Coastwise / Maritime,Beverages & Tobacco,11711.79,1730000
DTS-2024-027,2024,Q2,Central Visayas,Northern Mindanao,Coastwise / Maritime,Crude Materials Inedible,17865.72,2130000
DTS-2024-028,2024,Q2,Western Visayas,CALABARZON,Coastwise / Maritime,Food & Live Animals,16807.56,2100000
DTS-2024-029,2024,Q2,Central Luzon,Davao Region,Overland / Road,Manufactured Goods,18113.5,5220000
DTS-2024-030,2024,Q2,Northern Mindanao,Central Visayas,Coastwise / Maritime,Agricultural Raw Materials,24751.63,3670000
DTS-2024-031,2024,Q2,CALABARZON,Western Visayas,Air Freight,Machinery & Transport Equipment,509.77,4520000
DTS-2024-032,2024,Q2,Davao Region,National Capital Region,Coastwise / Maritime,Mineral Fuels & Lubricants,33571.64,6190000
DTS-2024-033,2024,Q2,National Capital Region,Central Visayas,Overland / Road,Chemicals & Related Products,13319.99,1650000
DTS-2024-034,2024,Q3,Central Luzon,Northern Mindanao,Air Freight,Miscellaneous Manufactured Articles,533.13,4040000
DTS-2024-035,2024,Q3,Western Visayas,Davao Region,Coastwise / Maritime,Beverages & Tobacco,12224.21,1790000
DTS-2024-036,2024,Q3,Northern Mindanao,CALABARZON,Coastwise / Maritime,Crude Materials Inedible,16068.58,1950000
DTS-2024-037,2024,Q3,CALABARZON,Central Luzon,Coastwise / Maritime,Food & Live Animals,14528.88,1830000
DTS-2024-038,2024,Q3,Davao Region,Western Visayas,Overland / Road,Manufactured Goods,16550.94,4870000
DTS-2024-039,2024,Q3,National Capital Region,Northern Mindanao,Coastwise / Maritime,Agricultural Raw Materials,24678.79,3620000
DTS-2024-040,2024,Q3,Central Visayas,CALABARZON,Air Freight,Machinery & Transport Equipment,595.73,5370000
DTS-2024-041,2024,Q4,Western Visayas,Davao Region,Coastwise / Maritime,Mineral Fuels & Lubricants,28598.71,5230000
DTS-2024-042,2024,Q4,Central Luzon,Central Visayas,Overland / Road,Chemicals & Related Products,14251.5,1790000
DTS-2024-043,2024,Q4,Northern Mindanao,Western Visayas,Air Freight,Miscellaneous Manufactured Articles,374.16,2810000
DTS-2024-044,2024,Q4,CALABARZON,National Capital Region,Coastwise / Maritime,Beverages & Tobacco,14011.2,2040000
DTS-2024-045,2024,Q4,Davao Region,Central Visayas,Coastwise / Maritime,Crude Materials Inedible,18113.97,2190000
DTS-2024-046,2024,Q4,National Capital Region,Northern Mindanao,Coastwise / Maritime,Food & Live Animals,13469.7,1680000
DTS-2024-047,2024,Q4,Central Visayas,Western Visayas,Overland / Road,Manufactured Goods,18516.71,5380000
DTS-2024-048,2024,Q4,Western Visayas,CALABARZON,Coastwise / Maritime,Agricultural Raw Materials,19991.57,2880000
DTS-2024-049,2024,Q4,Central Luzon,Davao Region,Air Freight,Machinery & Transport Equipment,496.05,4630000
DTS-2024-050,2024,Q4,Northern Mindanao,Central Visayas,Coastwise / Maritime,Mineral Fuels & Lubricants,29639.09,5490000
DTS-2024-051,2024,Q4,CALABARZON,National Capital Region,Overland / Road,Chemicals & Related Products,13503.98,1700000
DTS-2024-052,2024,Q4,Davao Region,Western Visayas,Air Freight,Miscellaneous Manufactured Articles,488.37,3750000
DTS-2024-053,2024,Q4,National Capital Region,Central Luzon,Coastwise / Maritime,Beverages & Tobacco,13095.55,1880000
DTS-2024-054,2024,Q4,Central Visayas,Northern Mindanao,Coastwise / Maritime,Crude Materials Inedible,18588.88,2250000
DTS-2024-055,2024,Q4,Western Visayas,CALABARZON,Coastwise / Maritime,Food & Live Animals,18075.95,2280000
DTS-2024-056,2024,Q4,Central Luzon,Davao Region,Overland / Road,Manufactured Goods,14521.44,4120000
DTS-2024-057,2024,Q4,Northern Mindanao,Central Visayas,Coastwise / Maritime,Agricultural Raw Materials,19465.24,2830000
DTS-2024-058,2024,Q4,CALABARZON,Western Visayas,Air Freight,Machinery & Transport Equipment,648.1,5990000
DTS-2024-059,2024,
