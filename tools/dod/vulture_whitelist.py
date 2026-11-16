"""Vulture whitelist of DoD 3 (`python -m vulture src tools/dod/vulture_whitelist.py --min-confidence 60`).

Vulture reports names that it thinks are unused. Add each false positive below as one line that uses the name,
with the reason as a comment on the same line. Example form: `_.model_config  # pydantic reads it by name`.

The list is empty until the src modules land. The coordinator adds the entries after S0.6.
"""
