# Singapore resale HDB purchase simulator

A local simulator for buying a resale HDB flat with a bank or HDB loan, as one owner or two. It helps you decide
when to buy, what you can afford, and how CPF, cash and investments pay for it.

Scope: first-time couples who are Singapore citizens, permanent residents (PRs), or a citizen + PR mix. Residency
sets the ABSD rate, whether an HDB loan is allowed, and the Family, Enhanced (EHG) and Proximity housing grants.
A foreigner cannot own an HDB flat. Singles, second-timers, BTO flats and private property are not modelled.

```bash
uv sync
uv run streamlit run app.py      # serves http://127.0.0.1:8501 (open it in your browser)
uv run pytest                    # tests use the synthetic example only
```

- The **Your plan** tab answers four questions: when to buy, what price and renovation you can afford, how much
  cash and CPF you need by the purchase date, and what is left after buying. The **Policy**
  tab shows the rules behind them.
- On first run the app shows made-up example numbers. Click **Set up your profile** to enter your own; they are saved
  to `private_data/household.yaml` (git-ignored, never leaves this computer) and loaded every time after that.
  Use **Edit your profile** in the sidebar to change them, or edit the file directly.
- Set `HDB_HOUSEHOLD=/path/to/household.yaml` to load and save a different profile file.
- Every rule value is in `policy/sg_2026.yaml`; re-check it against the linked sources and update `checked_on`.
- Amounts are nominal SGD unless marked as today's money. Planning estimates, not financial advice.
