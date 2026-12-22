# Licensing notes (2026-12-12)

Decision, 2026-12-12 (owner, later): Stingray's licence matches Dolphin and Orca, the proprietary and commercial notice in LICENSE. No licence is granted without a signed commercial licence agreement with OpenTail. The PolyForm Noncommercial text is no longer the licence.

Not legal advice. The ideas discussed when the licence changed, kept so the decision can be revisited.

## Decision

- 2026-12-12: OpenTail-authored Stingray code moved from MIT to the **PolyForm Noncommercial License 1.0.0**
  (`LICENSE`, commit `e8213067`). Earlier MIT downloads were few and unpromoted; the owner chose not to mention them.
- OpenTail.Dolphin and OpenTail.Orca are **proprietary commercial** (any use needs a signed licence).

## What PolyForm Noncommercial means here

- Free without asking: personal use (study, research, hobby, private entertainment with no expected commercial
  application) and noncommercial organisations (charities, education, public research, public health and safety,
  environment, government).
- Needs a licence from OpenTail: use inside a business for its work, products or services built on it, hosting it for
  customers, distributing changed versions commercially.
- A violator who is told has 32 days to come into line before the licence ends.
- Grey areas exist (a freelancer "experimenting" for paid work); enforcement is the owner's call.

## Dual licensing

The owner holds the copyright, and a licence restricts only others. So Stingray can be published under PolyForm
Noncommercial and, at the same time, sold under a proprietary licence, alone or bundled with Dolphin and Orca.

| | PolyForm Noncommercial (current) | Proprietary commercial |
|---|---|---|
| Businesses | must obtain a licence | must obtain a licence |
| Individuals, research, charities | free | must obtain a licence |
| Visibility, bug reports, word of mouth | some | almost none |
| Owner bundling with Dolphin/Orca | allowed | allowed |
| Commercial revenue | unaffected | unaffected |

Recommendation at the time: keep PolyForm Noncommercial for Stingray (reach at no commercial cost); proprietary suits
Dolphin and Orca (business integration tools).

## When to reconsider proprietary

- The code should not be studied or used by hobbyists or competitors at all.
- Stingray will only ever be sold inside a paid product, never offered as a standalone download.
- An investor or buyer wants everything under one proprietary licence.

A change affects only future versions.

## Integration with Dolphin and Orca

- Stingray takes **no package dependency** on Dolphin or Orca, so each keeps its licence and Stingray users are never
  forced into a commercial licence by accident.
- Links are protocol-level: Stingray's `/v1/embeddings` and `/v1/rerank` serve Dolphin's retrieval; Stingray's tool
  runtime calls Orca's tools as an MCP client (features plan, items 1.0 and 5).
- The owner may still ship a proprietary bundle of all three.

## Open

- [ ] Contributor agreement: under PolyForm Noncommercial, outside contributions arrive noncommercial-only unless the
  contributor also grants OpenTail broader rights. A short contributor licence agreement would cover commercial
  licensing of their parts; its wording is for the owner (or a lawyer) to approve. Deferrable until the first outside
  contribution.
- [ ] A written commercial licence template for companies that ask.
