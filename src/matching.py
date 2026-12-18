"""Match leads to salespeople: who should take which lead, within each person's capacity.

Method: Gonzalez-Flores & Sosa-Gomez (2026), "Matching Leads to Sales Representatives",
Mathematics 14(24), 4661, doi 10.3390/math14244661. Two logistic regressions of won/lost:
  skill: lead features + salesperson                          (one global ranking of people)
  match: lead features + salesperson + salesperson x industry (people differ by segment)
then a capacitated assignment that maximizes expected wins.

Train with train.py, serve with serve.py. Settings are in params.yaml.
"""
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline

P = yaml.safe_load((Path(__file__).resolve().parent.parent / "params.yaml").read_text(encoding="utf-8"))
SLACK, BATCH = P["slack"], P["batch"]
SETTLED = pd.Timedelta(days=P["settled_days"])
TEST_FROM, TEST_TO = pd.Timestamp(P["test_from"]), pd.Timestamp(P["test_to"])
# Simulator name -> Odoo name (same map as odoo_import/import_csv.py), so the API speaks Odoo names.
INDUSTRY = {"Retail": "Wholesale/Retail", "Logistics": "Transportation/Logistics", "Healthcare": "Health/Social",
            "Finance": "Finance/Insurance", "IT Services": "IT/Communication"}


def lead_features(country, industry, source, campaign, function, employees, tags):
    """Only what is known before someone takes the lead. Empty values are simply absent."""
    f = {"country": country, "industry": industry, "source": source, "campaign": campaign,
         "function": (function or "").lower()}
    f = {k: v for k, v in f.items() if v}
    if employees:
        f["log_employees"] = math.log10(employees)
    return f | {f"tag={t}": 1 for t in tags}


def with_user(f, user, match=True):
    """Add the salesperson to the lead features, and the salesperson x industry term if `match`."""
    f = {**f, "user": user}
    if match and "industry" in f:
        f["user_industry"] = f"{user}|{f['industry']}"
    return f


def load(csv_dir):
    """Read the CSVs into one row per lead: features `x`, `user`, `team`, outcome and dates."""
    t = {n: pd.read_csv(f"{csv_dir}/{n}.csv") for n in
         ["crm_lead", "res_partner", "res_partner_industry", "res_country", "res_users", "crm_team",
          "utm_source", "utm_campaign", "crm_lead_tag_rel", "crm_tag"]}
    name = {n: dict(zip(d["id"], d["name"])) for n, d in t.items() if n not in ("crm_lead", "crm_lead_tag_rel")}
    p = t["res_partner"].set_index("id")
    company = {n: i for i, n in p.name[p.is_company].items()}
    tags = t["crm_lead_tag_rel"].groupby("lead_id").tag_id.apply(lambda s: [name["crm_tag"][i] for i in s]).to_dict()
    leads = t["crm_lead"]
    xs = []
    for r in leads.itertuples():
        c = p.parent_id[r.partner_id] if r.partner_id == r.partner_id else company.get(r.partner_name)
        ind, emp = (p.industry_id[c], p.x_employee_count[c]) if c else (None, None)
        ind = name["res_partner_industry"].get(ind)
        xs.append(lead_features(name["res_country"].get(r.country_id), INDUSTRY.get(ind, ind),
                                name["utm_source"].get(r.source_id), name["utm_campaign"].get(r.campaign_id),
                                r.function if isinstance(r.function, str) else "",
                                emp if emp == emp else None, tags.get(r.id, [])))
    users = t["res_users"]
    teams = users.groupby("sale_team_id").name.apply(list).to_dict()
    return pd.DataFrame({"id": leads.id, "x": xs, "user": leads.user_id.map(name["res_users"]), "team": leads.team_id,
                         "won": leads.won_status == "won", "created": pd.to_datetime(leads.create_date),
                         "closed": pd.to_datetime(leads.date_closed)}), teams


def history(df, until):
    """Assigned leads whose outcome was known at `until`."""
    return df[df.user.notna() & (df.created < until - SETTLED) & (df.closed < until)]


def fit(train, match):
    """Fit one regression; the L2 strength is chosen on the latest 30% of the history, then refit on all of it."""
    X, y = [with_user(x, u, match) for x, u in zip(train.x, train.user)], train.won.to_numpy()
    cut = int(len(X) * .7)
    make = lambda c: make_pipeline(DictVectorizer(), LogisticRegression(C=c, max_iter=2000))  # noqa: E731
    best = min(P["C"],
               key=lambda c: log_loss(y[cut:], make(c).fit(X[:cut], y[:cut]).predict_proba(X[cut:])[:, 1]))
    return make(best).fit(X, y)


def pair_probs(model, xs, users, match=True):
    """Win probability of every lead (row) with every salesperson (column)."""
    pairs = [with_user(x, u, match) for x in xs for u in users]
    return model.predict_proba(pairs)[:, 1].reshape(len(xs), len(users))


def capacity(n_leads, n_users):
    return math.ceil(SLACK * n_leads / n_users)


def assign(score, room):
    """Give each lead to exactly one person, maximizing total score, never above a person's room.

    Args:
        score: Array leads x people.
        room: Number of leads each person can still take; the sum must cover all leads.

    Returns:
        Column index of the chosen person for each lead.
    """
    slots = np.repeat(np.arange(len(room)), np.minimum(room, len(score)))
    if len(slots) < len(score):
        raise ValueError("not enough capacity for these leads")
    return slots[linear_sum_assignment(score[:, slots], maximize=True)[1]]


def prices(P):
    """What one unit of each person's capacity is worth (duals of the assignment LP).

    When leads come one at a time, rank by probability minus price: it keeps a strong person free
    for the leads where only they make a difference.
    """
    n, r = P.shape
    i, j = np.divmod(np.arange(n * r), r)
    one = np.ones(n * r)
    res = linprog(-P.ravel(), A_eq=coo_matrix((one, (i, np.arange(n * r)))), b_eq=np.ones(n),
                  A_ub=coo_matrix((one, (j, np.arange(n * r)))), b_ub=np.full(r, SLACK * n / r), method="highs")
    assert res.success, res.message
    return -res.ineqlin.marginals


def true_probs(csv_dir, df, users):
    """Simulator truth: win probability of each lead with each salesperson. For evaluation only."""
    gt = pd.read_csv(f"{csv_dir}/ground_truth.csv").set_index("lead_id").loc[df.id]
    s = pd.read_csv(f"{csv_dir}/ground_truth_sales.csv")
    s["user"] = "Sales " + s.user_id.astype(str)
    compat = s.pivot(index="industry_id", columns="user",
                     values="compat")
    skill = s.groupby("user").skill.first()
    own = np.array([compat.at[i, u] if isinstance(u, str) else 0 for i, u in zip(gt.true_industry_id, df.user)])
    base = np.log(gt.p_won / (1 - gt.p_won)).to_numpy() - gt.user_skill.to_numpy() - own
    z = base[:, None] + skill[users].to_numpy() + compat.loc[gt.true_industry_id, users].to_numpy()
    return 1 / (1 + np.exp(-z))


def evaluate(csv_dir, df, teams):
    """Train on leads known at TEST_FROM, then replay the following leads in batches.

    Expected wins use the simulator's true probabilities, so policies are compared on pairs that never happened.
    """
    train = history(df, TEST_FROM)
    skill, match = fit(train, False), fit(train, True)
    test = df[(df.created >= TEST_FROM) & (df.created < TEST_TO)]
    known = test[test.user.notna() & test.closed.notna()]
    ll = {k: log_loss(known.won, m.predict_proba([with_user(x, u, k == "match") for x, u in
                                                  zip(known.x, known.user)])[:, 1])
          for k, m in (("skill", skill), ("match", match))}
    wins = Counter()
    for team, users in teams.items():
        t, tr = test[test.team == team], train[train.team == team]
        P = {"skill": pair_probs(skill, t.x, users, False), "match": pair_probs(match, t.x, users),
             "oracle": true_probs(csv_dir, t, users)}
        lam = prices(pair_probs(match, tr.x.tail(1000), users))
        size = max(len(users), round(BATCH * len(t) / len(test)))  # this team's share of a 300-lead batch
        for s in range(0, len(t), size):
            true = P["oracle"][s:s + size]
            n, rows = len(true), np.arange(len(true))
            room = np.full(len(users), capacity(n, len(users)))
            wins["random"] += true.mean(axis=1).sum()
            for k in ("skill", "match", "oracle"):
                wins[k] += true[rows, assign(P[k][s:s + size], room)].sum()
            for i in rows:  # same leads, but decided one by one like the button in Odoo
                j = assign(P["match"][[s + i]] - lam, room)[0]
                room[j] -= 1
                wins["match_one_by_one"] += true[i, j]
    m = {f"wins_{k}": float(v) for k, v in wins.items()}
    m |= {"gain_vs_random": wins["match"] / wins["random"] - 1, "gain_vs_skill": wins["match"] / wins["skill"] - 1,
          "log_loss_skill": ll["skill"], "log_loss_match": ll["match"], "test_leads": len(test),
          "train_leads": len(train)}
    return {k: round(v, 4) for k, v in m.items()}


def recommend(bundle, leads, open_leads):
    """Rank the team for each lead and pick one person per lead.

    Args:
        bundle: Result of train_bundle: the match model and the capacity prices.
        leads: Dicts with `features` (arguments of lead_features) and `users` (names in the lead's team).
        open_leads: Name -> number of open leads that person already has.

    Returns:
        One dict per lead: `user` (the pick) and `ranking` (best first).
    """
    out = [None] * len(leads)
    by_team = {}
    for i, lead in enumerate(leads):
        by_team.setdefault(tuple(sorted(lead["users"])), []).append(i)
    clf, vec = bundle["model"][-1], bundle["model"][0]
    for users, idx in by_team.items():
        load_ = np.array([open_leads.get(u, 0) for u in users])
        room = np.maximum(0, capacity(load_.sum() + len(idx), len(users)) - load_)
        xs = [lead_features(**leads[i]["features"]) for i in idx]
        P = pair_probs(bundle["model"], xs, users)
        score = P - np.array([bundle["prices"].get(u, 0) for u in users])
        for i, x, p, sc, j in zip(idx, xs, P, score, assign(score, room)):
            fits = [clf.coef_[0][vec.vocabulary_[k]] if (k := f"user_industry={u}|{x.get('industry')}")
                    in vec.vocabulary_ else 0 for u in users]
            ranking = [{"user": u, "win_probability": round(float(p[k]), 4), "industry_fit": round(float(fits[k]), 2),
                        "open_leads": int(load_[k]), "has_room": bool(room[k] > 0)}
                       for k, u in sorted(enumerate(users), key=lambda e: (room[e[0]] == 0, -sc[e[0]]))]
            out[i] = {"user": users[j], "ranking": ranking}
    return out


def train_bundle(df, teams):
    """Fit the model to serve on the whole known history, with the capacity prices of each team."""
    final = history(df, df.created.max())
    model = fit(final, True)
    price = {u: float(v) for t, users in teams.items() for u, v in
             zip(users, prices(pair_probs(model, final.x[final.team == t].tail(1000), users)))}
    return {"model": model, "prices": price}
