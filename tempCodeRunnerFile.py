# -------------------------
# Step 2: Data Preprocessing
# -------------------------

# 1. Date_of_Journey -> Day and Month
df["Date_of_Journey"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y")
df["Journey_day"] = df["Date_of_Journey"].dt.day
df["Journey_month"] = df["Date_of_Journey"].dt.month

# Drop original column
df.drop("Date_of_Journey", axis=1, inplace=True)

# 2. Departure Time -> Hour and Minute
df["Dep_Time"] = pd.to_datetime(df["Dep_Time"])
df["Dep_hour"] = df["Dep_Time"].dt.hour
df["Dep_minute"] = df["Dep_Time"].dt.minute
df.drop("Dep_Time", axis=1, inplace=True)

# 3. Arrival Time -> Hour and Minute
df["Arrival_Time"] = pd.to_datetime(df["Arrival_Time"], errors='coerce')
df["Arrival_hour"] = df["Arrival_Time"].dt.hour
df["Arrival_minute"] = df["Arrival_Time"].dt.minute
df.drop("Arrival_Time", axis=1, inplace=True)

# 4. Duration -> total minutes
def convert_duration(x):
    x = x.strip()
    hours = 0
    minutes = 0
    if "h" in x:
        hours = int(x.split("h")[0].strip())
        x = x.split("h")[1]
    if "m" in x:
        minutes = int(x.replace("m","").strip())
    return hours * 60 + minutes

df["Duration_minutes"] = df["Duration"].apply(convert_duration)
df.drop("Duration", axis=1, inplace=True)

# 5. Total Stops -> numeric
df["Total_Stops"] = df["Total_Stops"].replace({
    "non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
    "4 stops": 4
})
df["Total_Stops"] = df["Total_Stops"].fillna(0).astype(int)

# Drop Route and Additional_Info (less useful)
df.drop(["Route", "Additional_Info"], axis=1, inplace=True)

# Preview cleaned data
print("\nPreprocessed Data (first 5 rows):\n", df.head())
