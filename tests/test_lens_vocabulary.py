"""
Python-specific module: test lens vocabulary -- a block and an agent tool never share a name: functional
Copyright 2026 ray-tracing-shapely authors and contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

===============================================================================
A block and an agent tool are reached by name from the same assistant. Where
both have one name and different inputs, the assistant must guess which it is
calling (dev_doc/architecture/05_vocabulary.md, "Names an agent sees twice";
C-VOCAB-02). One such pair was published before the rule and is listed; the
list only shrinks.
===============================================================================
"""

from __future__ import annotations

import pytest

#: Names published as both a block and a tool before the rule. Only shrinks.
SHARED_BEFORE_THE_RULE = frozenset({"lens_merit"})


@pytest.fixture(autouse=True)
def _own_registry(monkeypatch):
    """Register into a copy of the tool registry, so the tests after these see it as they found it."""
    from ray_tracing_shapely.analysis import agentic_tools, tool_registry
    monkeypatch.setattr(agentic_tools, "_RUN_FILE_LOADERS", dict(agentic_tools._RUN_FILE_LOADERS))
    monkeypatch.setattr(tool_registry, "_REGISTRY", list(tool_registry._REGISTRY))
    monkeypatch.setattr(tool_registry, "_EXTERNAL_TOOLS", list(tool_registry._EXTERNAL_TOOLS))
    monkeypatch.setattr(tool_registry, "_WITHDRAWN_TOOLS", dict(tool_registry._WITHDRAWN_TOOLS))


def _names():
    from ray_tracing_shapely.analysis.tool_registry import get_exposed_tools
    from ray_tracing_shapely.blocks.registry import list_blocks

    from ray_tracing_shapely_optiland import agentic, lens_blocks  # noqa: F401  (registers the lens blocks)
    agentic.register()
    tools = {t["name"] if isinstance(t, dict) else getattr(t, "__name__", str(t)) for t in get_exposed_tools()}
    return tools, set(list_blocks())


def test_no_new_name_is_both_a_block_and_a_tool():
    tools, blocks = _names()
    shared = tools & blocks
    assert shared <= SHARED_BEFORE_THE_RULE, f"give the tool a name no block has: {sorted(shared - SHARED_BEFORE_THE_RULE)}"


def test_the_shared_list_only_shrinks():
    tools, blocks = _names()
    gone = SHARED_BEFORE_THE_RULE - (tools & blocks)
    assert not gone, f"no longer shared; take them out of SHARED_BEFORE_THE_RULE: {sorted(gone)}"
