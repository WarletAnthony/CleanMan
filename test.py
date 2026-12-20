import pandas as pd

import cleanman as cm  # ou : import cleanman as bold

df = pd.DataFrame(
    {
        "ville": ["Paris", "Paris", None, "Marseille", "Nice"],
        "age": [25, 25, 32, 145, None],
        "salaire": [2500, 2500, 2800, 3000, 55000],
    }
)

cm.quick(df)
df = cm.doubles(df, "ville")
