from kerfur_core.affect import AffectEngine
from kerfur_core.context import ContextAssembler, split_frontmatter
from kerfur_core.store import MemoryStore

from conftest import insert_memory


def make(home, **kw):
    affect = AffectEngine()
    store = MemoryStore(home / "memory.db")
    return ContextAssembler(home / "persona", store, affect, **kw), affect


def test_frontmatter_is_stripped_and_max_tokens_read(home):
    ctx, _ = make(home)
    assert ctx.identity.ok and ctx.identity.max_tokens == 250
    assert "max_tokens" not in ctx.identity.body
    assert "test fixture cat" in ctx.identity.body


def test_no_frontmatter_passes_through():
    meta, body = split_frontmatter("just text")
    assert meta == {} and body == "just text"


def test_prefix_is_stable_and_suffix_carries_the_trigger(home):
    ctx, affect = make(home)
    a = ctx.assemble("What woke you: [address] hello")
    affect.nudge(0.5, 0.0, 0.0)
    b = ctx.assemble("What woke you: [address] again")
    assert a.cacheable_prefix == b.cacheable_prefix
    assert a.volatile_suffix != b.volatile_suffix
    assert a.volatile_suffix.endswith("What woke you: [address] hello")
    assert "pleasure=+0.50" in b.volatile_suffix
    assert not a.degraded


def test_empty_store_is_valid_not_degraded(home):
    ctx, _ = make(home)
    out = ctx.assemble("x")
    assert "What Kerfur remembers" not in out.cacheable_prefix
    assert not out.degraded
    assert out.slot_tokens[2] == 0


def test_core_rows_appear_highest_salience_first(home):
    insert_memory(home / "memory.db", "low row", salience=0.1)
    insert_memory(home / "memory.db", "high row", salience=0.9)
    insert_memory(home / "memory.db", "archival row", salience=1.0, tier=2)
    ctx, _ = make(home)
    prefix = ctx.assemble("x").cacheable_prefix
    assert prefix.index("high row") < prefix.index("low row")
    assert "archival row" not in prefix


def test_core_is_cut_by_whole_rows_and_marks_degraded(home):
    insert_memory(home / "memory.db", "one two three four five six", salience=0.9)
    insert_memory(home / "memory.db", "seven eight nine ten eleven twelve", salience=0.5)
    ctx, _ = make(home, core_max_tokens=10)   # header is 3 words, first row 6
    out = ctx.assemble("x")
    assert "one two three" in out.cacheable_prefix
    assert "seven" not in out.cacheable_prefix
    assert out.degraded


def test_reload_picks_up_a_new_row(home):
    ctx, _ = make(home)
    before = ctx.core.hash
    insert_memory(home / "memory.db", "she likes ear scratches")
    assert ctx.reload_core() is True
    assert ctx.core.hash != before
    assert ctx.reload_core() is False


def test_missing_persona_file_degrades_without_raising(home):
    (home / "persona" / "voice.md").unlink()
    ctx, _ = make(home)
    out = ctx.assemble("x")
    assert out.degraded
    assert out.slot_hashes[1] == "missing"


def test_facts_block_only_when_given(home):
    ctx, _ = make(home)
    assert "Facts:" not in ctx.assemble("x").volatile_suffix
    assert "Facts:\nneck homed" in ctx.assemble("x", agent_result="neck homed").volatile_suffix
