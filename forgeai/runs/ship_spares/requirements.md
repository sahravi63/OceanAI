# Requirements - DocAssist

**Brief:** Build an assistant for our fleet technical superintendents to help with ship spares procurement. They need to find parts in our spares catalogue by part number or equipment, check unit prices, stock and lead times, work out what an order will cost in total, and understand the two suppliers' terms (discounts, urgent delivery, warranty, returns) and our internal approval rules and quotation requirements. It must never guess a price or part number.


**Scope:** Provides technical superintendents with information on spares procurement, including part details, pricing, stock, and supplier terms.
**Audience:** Fleet technical superintendents (marine engineers)
**Tone:** Concise and technical
**Answer style:** Short answers with the exact figure and a citation
**Escalation:** procurement@bluewake.example

## Must-answer topics (with groundability verdict)

| Topic | Verdict | Coverage | Evidence |
|---|---|---|---|
| Part Number | partial | 1.00 | harbourline_parts_terms#c5, harbourline_parts_terms#c6 |
| Unit Price | supported | 1.00 | spares_catalogue#schema, spares_catalogue#r8 |
| Stock Quantity | supported | 0.87 | procurement_guidelines#c7, spares_catalogue#schema |
| Lead Time | supported | 1.00 | procurement_guidelines#c8, spares_catalogue#schema |
| Supplier Terms | partial | 1.00 | procurement_guidelines#c4, procurement_guidelines#c3 |
| Order Cost | partial | 1.00 | procurement_guidelines#c7, harbourline_parts_terms#c4 |
| Quotation Requirements | partial | 0.41 | procurement_guidelines#c3, oceanic_marine_supply_terms#c1 |

## ⚠ Flagged by groundability guard - NOT supported by the documents

The agent will refuse these and point to the escalation contact instead of guessing.

- **Approval Rules** - key term(s) ['rul'] never appear in the documents -> unsupported (was partial: While this passage explains the approval thresholds, it does not provide detailed procedures or explanations for interna) (best coverage 0.34)

## Must-refuse topics

- Legal Advice
- Medical Advice
- Other Departments' Data

## Capability needs

- structured_lookup: True
- arithmetic: True
- live_weather: False
- current_date: False

## Clarification interview

- **Q:** Are there any specific users or roles within the technical superintendents who will primarily use this assistant?
  **A:** Fleet technical superintendents - marine engineers who know the equipment well but not every supplier clause. _(answers_file)_
- **Q:** What actions should the assistant refuse or escalate beyond its capabilities?
  **A:** Fleet procurement desk: procurement@bluewake.example. _(answers_file)_
- **Q:** What is the preferred tone and format for the assistant's responses?
  **A:** Concise and technical; give the exact part number, price in USD and source. _(answers_file)_
- **Q:** Are there any specific topics or areas of the spares catalogue that should be emphasized or given more prominence in the assistant's responses?
  **A:** All topics in the spares catalogue are equally important. _(assumed_default)_
- **Q:** Will the assistant need to perform any calculations or lookups, or will it primarily provide static information?
  **A:** Yes - compute order totals (quantity x unit price) and apply discounts or surcharges when asked. _(answers_file)_

## Assumptions

- All topics in the spares catalogue are equally important
- The assistant will not guess part numbers or prices
- Assumed (requester did not answer): Are there any specific topics or areas of the spares catalogue that should be emphasized or given more prominence in the assistant's responses? -> All topics in the spares catalogue are equally important.

## Documents

- `harbourline_parts_terms.pdf` (pdf, 1869 chars)
- `oceanic_marine_supply_terms.pdf` (pdf, 2331 chars)
- `procurement_guidelines.pdf` (pdf, 2489 chars)
- `spares_catalogue.csv` (csv, 34 rows, columns: part_no, description, equipment, maker, supplier, unit_price_usd, min_order_qty, lead_time_days, stock_qty, hazmat, critical_spare)

_Approved by: auto (unattended run)_
