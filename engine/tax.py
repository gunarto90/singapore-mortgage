"""Singapore resident income tax (simplified: chargeable = gross - employee CPF - reliefs)."""

from engine.policy import IncomeTaxPolicy
from engine.tiers import progressive


def annual_income_tax(
    annual_gross: float, annual_employee_cpf: float, reliefs: float, policy: IncomeTaxPolicy
) -> float:
    chargeable = max(0.0, annual_gross - annual_employee_cpf - reliefs)
    return progressive(chargeable, policy.brackets)
