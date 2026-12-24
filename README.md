# Singapore resale HDB purchase simulator

A local simulator for buying a resale HDB flat with a bank or HDB loan, as one owner or two. It compares when to buy, how much
to borrow, how to split CPF, cash and ETFs, and the cost against renting.

Scope: first-time couples who are Singapore citizens, permanent residents (PRs), or a citizen + PR mix. Residency
sets the ABSD rate, whether an HDB loan is allowed, and the Family, Enhanced (EHG) and Proximity housing grants.
A foreigner cannot own an HDB flat. Singles, second-timers, BTO flats and private property are not modelled.

```bash
uv sync
uv run streamlit run app.py      # serves http://127.0.0.1:8501 (open it in your browser)
uv run pytest                    # tests use the synthetic example only
```

- The **Your plan** tab answers four questions: when to buy, what price and renovation you can afford, how much
  cash and CPF you need by the purchase date, and what is left after buying. Everything else is under **Details**.
- On first run the app shows made-up example numbers. Click **Set up your profile** to enter your own; they are saved
  to `private_data/household.yaml` (git-ignored, never leaves this computer) and loaded every time after that.
  Use **Edit your profile** in the sidebar to change them, or edit the file directly.
- Set `HDB_HOUSEHOLD=/path/to/household.yaml` to load and save a different profile file.
- Every rule value is in `policy/sg_2026.yaml`; re-check it against the linked sources and update `checked_on`.
- Amounts are nominal SGD. Planning estimates, not financial advice.
