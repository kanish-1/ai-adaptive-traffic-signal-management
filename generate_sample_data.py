import os
import random
import pandas as pd
from datetime import datetime, timedelta

os.makedirs("sample_data", exist_ok=True)

directions = ["North", "South", "East", "West"]
rows = []
start_time = datetime(2026, 12, 30, 8, 0, 0)

for i in range(200):
    ts = start_time + timedelta(minutes=5 * i)
    hour = ts.hour
    peak = 1.8 if (8 <= hour <= 10 or 17 <= hour <= 20) else 1.0
    
    for direction in directions:
        cars = int(random.randint(5, 25) * peak)
        bikes = int(random.randint(3, 18) * peak)
        buses = random.randint(0, 4)
        trucks = random.randint(0, 3)
        total = cars + bikes + buses + trucks
        density = "High" if total > 45 else ("Medium" if total > 20 else "Low")
        green_time = min(60, max(15, int(total * 1.1)))
        
        rows.append({
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "direction": direction,
            "cars": cars,
            "motorcycles": bikes,
            "buses": buses,
            "trucks": trucks,
            "total_vehicles": total,
            "density_level": density,
            "recommended_green_sec": green_time
        })

df = pd.DataFrame(rows)
df.to_csv("sample_data/sample_traffic_data.csv", index=False)
print(f"Saved {len(df)} rows to sample_data/sample_traffic_data.csv")