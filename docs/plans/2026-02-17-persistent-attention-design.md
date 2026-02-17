# Persistent Attention: A Specification for AI Memory Through Extended Attention

**Date:** 2026-02-17
**Status:** Design (pre-implementation)
**Session:** d7b86231-15f2-41d6-ac62-5d7eacb29737

## Problem

Every AI interaction starts from zero. Models process tokens in a context window, generate a response, and forget. They have no past and no future — only the tokens in front of them right now.

Current solutions bolt memory onto models from the outside: extract facts with one LLM, store them in a vector database, retrieve them with similarity search, inject them back into the context window. This works, but it's inelegant — a separate mechanism for retrieval layered on top of a model that already has a retrieval mechanism built in (attention).

## Thesis

Persistent Attention (PA) extends the transformer's attention mechanism from operating within a single context to operating across time. The model attends to compressed, salience-weighted residues of past contexts using the same operation it uses for everything else. One mechanism. One new dimension. No bolt-on infrastructure.

## Origin and Context

This design emerged from a structured analysis of a Compass research report arguing that "structured persistent context" is the next universal primitive for AI. A four-agent DCF (Dialectical Cognition Framework) analysis — assumptions, premortem, challenge, and verification — stress-tested that thesis. The consensus: the report correctly identified the problem (AI amnesia) but proposed the wrong form factor (a three-layer infrastructure stack). The DCF team rated "structured persistent context as universal primitive" at 15-30% confidence, but rated "AI agents need better state management" at 90%.

Persistent Attention addresses the same problem through a different approach: instead of building memory infrastructure around models, extend the model's own attention to persist across time. Design a specification for this extension, not a product.

## Core Mechanism

Standard attention is a soft retrieval operation over the current context:

```
Attention(Q, K_current, V_current) = softmax(Q · K^T / sqrt(d_k)) · V
```

Persistent Attention adds one source:

```
PA(Q, K_current, V_current, K_persistent, V_persistent)
```

The query attends to both current tokens and persistent traces. The mechanism is identical. The only difference is the source of keys and values.

### What persists

Not raw tokens. Not extracted facts. Compressed, salience-weighted representations of past attention patterns — stored in the same embedding space the model already operates in.

Three points on a fidelity spectrum:

| Approach | What persists | Cost | Analogy |
|----------|--------------|------|---------|
| Raw | Full K/V pairs from all past contexts | Unbounded | Eidetic memory |
| **Compressed** | Learned compressions shaped by salience | **Bounded** | **Human long-term memory** |
| Distilled | Weight updates to the model itself | Fixed | Muscle memory |

The design targets **Compressed**: lossy, bounded, shaped by what mattered. This mirrors human memory — you carry a compressed residue of past experience, not a recording. The compression itself is the memory.

## Specification

Four operations define the algebra. Everything existing memory systems do (Mem0, Letta, Zep, LangGraph Store) reduces to compositions of these.

### 1. EXPERIENCE — context becomes traces

```
experience(context, salience_fn) -> {traces}
```

A context is processed. A salience function determines what was worth remembering — what surprised the model, what mattered to the task, what connected to existing knowledge. The output is a set of compressed traces in the model's embedding space.

This is where PA diverges from databases. A database stores what you tell it. Experience stores what mattered — determined by a learned function, not explicit developer writes.

### 2. ATTEND — query persistent memory

```
attend(query, memory, scope) -> retrieved_context
```

The same attention mechanism that operates within a context now operates across persistent memory. Current queries attend to persistent keys and retrieve persistent values. No new retrieval mechanism needed.

### 3. CONSOLIDATE — memory evolves over time

```
consolidate(memory, time) -> memory'
```

Reinforced traces (re-attended, re-experienced) strengthen. Contradicted traces trigger conflict resolution. Unreferenced traces decay. Related traces cluster and merge into higher-level representations.

This maps to human memory consolidation: episodic memories (raw experiences) gradually transform into semantic memories (extracted knowledge) and procedural memories (learned behaviors).

### 4. COMPOSE — scope and combine memories

```
compose(scope_a, scope_b) -> scope_ab
```

Memory traces live in scopes — hierarchical namespaces that determine what the model can attend to. Scopes compose through intersection (narrowing), union (broadening), and layering (priority ordering).

### Properties (Axioms)

| Property | Meaning |
|----------|---------|
| Attention compatibility | `attend` uses the same mechanism as standard transformer attention |
| Salience shapes memory | What persists is determined by a learned function, not explicit writes |
| Temporal decay | Unreinforced traces lose salience over time |
| Scope isolation | Traces in scope A are invisible to queries in scope B unless composed |
| Lossy compression | Memory trades fidelity for generalization — traces are compressions, not recordings |

## Developer Interface

The entire developer-facing surface reduces to one concept: **scoped generation**.

```python
# The minimal interface:
response = model.generate(prompt, persistent=scope)
```

One parameter. The model handles attending to past traces, experiencing the current interaction, compressing salient traces, and consolidating over time.

### Scope management

Scopes are hierarchical namespaces — the only abstraction developers manage:

```python
alice         = pa.scope(user="alice")
atlas_project = pa.scope(project="atlas")
backend_team  = pa.scope(team="backend")

# Compose scopes:
alice_on_atlas = pa.compose(alice, atlas_project)

# Generate with composed scope:
response = model.generate(
    "Review this PR",
    context=pr_diff,
    persistent=alice_on_atlas
)
```

### Scope hierarchy

```
            [global]           shared knowledge
           /        \
      [org]          [domain]  organizational / domain knowledge
      /    \             |
  [team]  [team]    [project]  team expertise / project context
    |                   |
  [user]            [session]  individual memory / ephemeral state
```

### Optional operations (advanced use cases)

```python
pa.reinforce(scope, "The deployment must use blue-green strategy")
pa.forget(scope, before="2025-01-01")
pa.forget(scope, about="old API design")
context = pa.attend("What did we decide about auth?", scope)
traces = pa.inspect(scope, query="authentication")
pa.grant(scope=alice_on_atlas, to=backend_team, access="read")
```

These are secondary. The primitive is `generate(prompt, persistent=scope)`.

### Comparison to existing approaches

| | Mem0/Zep/Letta | Persistent Attention |
|---|---|---|
| What persists | LLM-extracted facts (text) | Compressed attention patterns (embeddings) |
| Who decides what to store | A separate extraction pipeline | The salience function (part of the mechanism) |
| Retrieval | Vector similarity search | Attention (same mechanism as everything else) |
| Developer responsibility | Manage full lifecycle (add/search/update/delete) | Create scopes, generate with them |
| Schema | Developer-defined or LLM-inferred | Emergent from the embedding space |

The analogy: Mem0 is manual memory management (C's malloc/free). PA is garbage collection (Java/Python). The runtime handles what to remember and what to forget.

## Composability

Three composition operations produce emergent behaviors nobody explicitly programs:

| Operation | Effect |
|-----------|--------|
| Intersection (A AND B) | Narrows to traces relevant to both scopes |
| Union (A OR B) | Broadens to traces from either scope |
| Layering [A > B > C] | Attends to all with decreasing salience priority |

### Emergent behaviors

| Behavior | How it emerges |
|---|---|
| Organizational knowledge | Union of all team scopes, consolidated over time |
| Expertise development | Domain-scoped traces strengthen through repeated experience |
| Relationship understanding | Intersection of user scopes reveals shared context |
| Transfer learning | User-scoped traces surface in new projects when similar problems arise |
| Onboarding | New team member composes personal scope with team scope — gaps fill automatically |

### Scope isolation

Composition is directional. `compose(alice, team)` lets Alice attend to team knowledge. It does not expose Alice's private traces to the team. Write targets are separate from read composition. Sharing is always opt-in through explicit `grant` operations.

## Implementation Phases

The developer API stays the same across all phases. What changes is the quality underneath.

### Phase 1: Emulation layer (buildable today)

Approximate PA using current models + external infrastructure. Embedding models compress traces, a scoped store persists them, context injection places them in the window. Conceptually similar to Mem0/Letta, but designed around the PA specification. The spec is designed to be replaced by native implementations without changing the developer API.

### Phase 2: Inference-runtime integration (12-18 months)

Model providers integrate persistent KV caching into their inference runtimes. Compressed KV states stored per scope, auto-loaded on scope activation, consolidated between sessions. `persistent=scope` becomes a native API parameter.

### Phase 3: Model-native persistent attention (2-3 years)

Model architectures include persistent attention heads trained end-to-end. Salience functions are learned. Compression is optimal. Google's Titans paper represents early research in this direction.

## Deliverables

| Deliverable | Description |
|-------------|------------|
| PA Specification | Formal document defining scope semantics, operation contracts, wire format, compliance criteria |
| Reference Implementation | Python/TypeScript library implementing PA over current models via the emulation layer |
| MCP Extension | PA as a fourth MCP primitive (Scopes) alongside Tools, Resources, Prompts |
| Benchmark Suite | Measures cross-session continuity, consolidation accuracy, scope isolation, composition correctness |

### MCP extension

MCP currently defines three primitives: Tools, Resources, Prompts. PA adds a fourth:

```
MCP + PA:
  Tools     executable functions (agent actions)
  Resources data for the model (context injection)
  Prompts   reusable templates (interaction patterns)
  Scopes    persistent attention namespaces (memory)
```

This rides MCP's existing momentum and multi-vendor governance (AAIF under Linux Foundation) for the fastest adoption path.

## Differentiation

PA occupies a gap between two existing camps:

- **Model architecture research** (Titans, MIRAS, Infini-attention) — too low-level for developers, published as papers, no developer-facing specification
- **Application memory services** (Mem0, Letta, Zep) — bolted on from outside, separate retrieval mechanism, developer manages full lifecycle

PA is the specification layer between them — abstract enough for developers, concrete enough for implementers. The same position SQL occupied between B-tree research and custom file-based data management.

## Falsification Criteria

The design is wrong if:

1. Context windows reach 100M+ tokens at commodity cost AND retrieval within huge contexts is solved — PA's compression loses its rationale (though scoping retains value)
2. Model providers ship incompatible proprietary memory systems and refuse to standardize — the spec fails without multi-vendor adoption
3. Most AI usage stays stateless — the memory problem is niche, not universal
4. A fundamentally different continuity mechanism emerges that doesn't resemble attention — PA targets the wrong abstraction

The strongest signal to watch: if Anthropic, OpenAI, and Google each ship proprietary memory systems within 18 months without converging on a shared interface, the window for a specification closes. The time to design and propose PA is while implementations are young and malleable.

## The Pitch

Every AI interaction is a one-night stand. The model has no past and no future — only the tokens in front of it right now.

Persistent Attention fixes this with one idea: let the model attend to its own past using the same mechanism it uses for everything else. Developers create scopes and generate with them. The model remembers automatically. No extraction pipelines, no external databases, no lifecycle management.

PA is the SQL of AI memory — the interface layer between developers and however AI persistence works.
