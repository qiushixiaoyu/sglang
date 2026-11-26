"""Options used by the fixed-width H20 Prefill migration planner."""

from types import SimpleNamespace

_OPTIONS = SimpleNamespace(
    expert_migration_budget=1,
    expert_migration_transport="ipc",
    block_moe_validate=False,
    block_moe_audit=False,
    enable_expert_migration=True,
    ep_dispatch_algorithm="block",
)


def options():
    return _OPTIONS


def migration_enabled():
    return _OPTIONS.enable_expert_migration


def enabled():
    return _OPTIONS.ep_dispatch_algorithm == "block"
