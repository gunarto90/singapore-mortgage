# Singapore resale HDB purchase simulator

A local simulator for buying a resale HDB flat with a bank loan, as one owner or two. It compares when to buy, how much
to borrow, how to split CPF, cash and ETFs, and the cost against renting.

Scope: first-time couples who are Singapore citizens, permanent residents (PRs), or a citizen + PR mix. Residency
sets the ABSD rate, whether an HDB loan is allowed, and the Family, Enhanced (EHG) and Proximity housing grants.
A foreigner cannot own an HDB flat. Singles, second-timers, BTO flats and private property are not modelled.

```bash
uv sync
mkdir -p private_data && cp examples/household.example.yaml private_data/household.yaml  # then edit
uv run streamlit run app.py      # serves http://127.0.0.1:8501 (open it in your browser)
uv run pytest                    # tests use the synthetic example only
```

- Real numbers live only in `private_data/` (git-ignored). Set `HDB_HOUSEHOLD=/path/to/household.yaml` to load a different household file.
- Every rule value is in `policy/sg_2026.yaml`; re-check it against the linked sources and update `checked_on`.
- Amounts are nominal SGD. Planning estimates, not financial advice.
