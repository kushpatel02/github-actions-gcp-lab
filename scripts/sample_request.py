"""Print a /predict request body built from the first 2 rows of the dataset."""
import json

from sklearn.datasets import load_breast_cancer

X = load_breast_cancer(as_frame=True).data
print(json.dumps({"instances": X.head(2).to_dict(orient="records")}))
