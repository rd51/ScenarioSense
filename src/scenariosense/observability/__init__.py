"""S5 observability: the evidence gate (rag/gate.py) and the hash-chained audit/trace log (audit.py).

`AuditLog(name).append(kind, payload, layer=..., actor=..., subject=..., refs=[...])` from any layer;
`python -m scenariosense audit verify|anchor|trace|lineage`. Tamper-evident, not tamper-proof (see audit.py).
"""
