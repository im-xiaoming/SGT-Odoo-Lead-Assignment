"""Run:  python src/test_matching.py"""
import numpy as np

from matching import assign, prices, recommend
from train import should_promote
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# A is slightly better at lead 0 but is the only one who can win lead 1: with one slot each, B gets lead 0.
P = np.array([[.5, .4], [.6, .1]])
assert list(assign(P, [1, 1])) == [1, 0]
assert list(assign(P, [2, 2])) == [0, 0]
try:
    assign(P, [1, 0])
    raise SystemExit("must refuse when capacity is short")
except ValueError:
    pass
assert prices(np.array([[.9, .1]] * 10))[0] > 0 == round(prices(np.array([[.9, .1]] * 10))[1], 9)

# A wins IT, B wins Finance; everything else equal.
X = [{"user": u, "industry": i, "user_industry": f"{u}|{i}"} for u in "AB" for i in ("IT", "Fin")] * 50
y = [x["user_industry"] in ("A|IT", "B|Fin") for x in X]
bundle = {"model": make_pipeline(DictVectorizer(), LogisticRegression()).fit(X, y), "prices": {}}
lead = lambda i: {"features": dict(country="", industry=i, source="", campaign="", function="", employees=0, tags=[]),  # noqa: E731
                  "users": ["A", "B"]}
assert [r["user"] for r in recommend(bundle, [lead("IT"), lead("Fin")], {})] == ["A", "B"]
full = recommend(bundle, [lead("IT")], {"A": 50, "B": 1})[0]
assert full["user"] == "B" == full["ranking"][0]["user"] and not full["ranking"][1]["has_room"]
assert recommend(bundle, [lead("")], {"new hire": 3})[0]["user"] in "AB"

new = {"log_loss_match": .40, "log_loss_skill": .41, "data_md5": "a"}
assert should_promote(new, None)
assert not should_promote({**new, "log_loss_match": .42}, None)           # fit adds only noise
assert not should_promote(new, {"log_loss_match": .39, "data_md5": "a"})  # live is better on the same data
assert should_promote(new, {"log_loss_match": .39, "data_md5": "b"})      # new data: scores do not compare
print("ok")
