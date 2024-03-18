import numpy as np
import pandas as pd

table1 = pd.read_csv(
    "/home/andre/Downloads/balanced_data.csv"
)  # Contains Subject, Session, and AD columns
table2 = pd.read_csv("/home/andre/Downloads/OASIS3_UDSb4_cdr.csv")

t1 = table1.copy()
t2 = table2.copy()

columns_to_select = [
    "Subject",
    "days_to_visit",
    "memory",
    "orient",
    "judgment",
    "commun",
]

t2 = t2[columns_to_select]

for id, row in t1.iterrows():
    sub = row["Subject"]
    ses = row["Session"]
    row2 = t2[t2["Subject"] == sub]
    line = [0, 365]
    passed = False
    for index, roww in row2.iterrows():
        diff = abs(int(row["Session"]) - int(roww["days_to_visit"]))
        day = int(roww["days_to_visit"])
        if diff < line[1]:
            passed = True
            line = [index, diff]
    if passed is False:
        t1.loc[id, "memory"] = np.nan
        t1.loc[id, "orient"] = np.nan
        t1.loc[id, "judgment"] = np.nan
        t1.loc[id, "commun"] = np.nan
    else:
        r = t2.iloc[line[0]]
        # Assign values directly from row2 to t1
        t1.loc[id, "memory"] = row2.loc[line[0], "memory"]
        t1.loc[id, "orient"] = row2.loc[line[0], "orient"]
        t1.loc[id, "judgment"] = row2.loc[line[0], "judgment"]
        t1.loc[id, "commun"] = row2.loc[line[0], "commun"]

t1.to_csv(
    "/home/andre/Downloads/blue_balls.csv", encoding="UTF-8", index=False
)
print(t1.shape)
