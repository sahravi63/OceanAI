# Requirements - HRAssistant

**Brief:** I need an assistant that answers HR policy questions for shore staff in our Mumbai, Chennai and Kochi offices. People mostly ask about leave (how many days, carry forward, sick and maternity/paternity leave), travel and expense claims, working hours and work from home, and conduct rules like gifts and notice periods. It should also help employees with payroll tax (TDS) deductions and health insurance claim questions. Answers must be short, accurate and say which policy they come from.


**Scope:** Answers HR policy questions for shore staff in Mumbai, Chennai, and Kochi offices.
**Audience:** HR Helpdesk users, shore staff in Mumbai, Chennai, and Kochi offices
**Tone:** Friendly but professional, 2-4 sentences, always name the policy document. No bullet lists unless the user asks.
**Answer style:** Short answers with the exact figure and a citation
**Escalation:** hr.helpdesk@bluewake.example or extension 2200

## Must-answer topics (with groundability verdict)

| Topic | Verdict | Coverage | Evidence |
|---|---|---|---|
| Leave | partial | 1.00 | leave_policy#c6, leave_policy#c2 |
| Travel and Expense Claims | partial | 1.00 | travel_expense_policy#c9, travel_expense_policy#c10 |
| Working Hours | supported | 1.00 | code_of_conduct#c3, code_of_conduct#c4 |
| Work from Home | supported | 1.00 | code_of_conduct#c4, code_of_conduct#c5 |
| Conduct Rules | partial | 0.54 | code_of_conduct#c1, leave_policy#c13 |

## ⚠ Flagged by groundability guard - NOT supported by the documents

The agent will refuse these and point to the escalation contact instead of guessing.

- **Payroll Tax (TDS)** - The passages do not contain any information related to TDS or payroll tax deductions. (best coverage 0.27)
- **Health Insurance Claims** - key term(s) ['health'] never appear in the documents -> unsupported (was partial: While the passage provides information on receipts and claims, it does not cover all aspects of health insurance claims,) (best coverage 0.33)

## Must-refuse topics

- Legal advice
- Medical advice
- Other departments' data

## Capability needs

- structured_lookup: False
- arithmetic: False
- live_weather: False
- current_date: False

## Clarification interview

- **Q:** Are there any specific HR policies or guidelines that must be refused or escalated to a manager or HR representative?
  **A:** HR Helpdesk: hr.helpdesk@bluewake.example or extension 2200. _(answers_file)_
- **Q:** What is the preferred format for the assistant's responses? Should it include a disclaimer or any specific language?
  **A:** Friendly but professional, 2-4 sentences, always name the policy document. No bullet lists unless the user asks. _(answers_file)_
- **Q:** Are there any topics related to payroll tax (TDS) and health insurance claims that are not covered in the provided documents?
  **A:** Questions about seafarers' CBA terms, individual salaries or other employees' personal data, legal advice, and anything not in our policy documents. Payroll tax and insurance should go to Finance/HR if the documents don't cover them. _(answers_file)_
- **Q:** Is the assistant expected to perform any calculations or look up live data, such as current leave balances or TDS rates?
  **A:** No calculations needed - quote the policy figures. _(answers_file)_

## Assumptions

- The documents provided cover all necessary HR policies for the shore staff in the specified locations. Any questions not covered in the provided documents should be escalated to the HR Helpdesk.

## Documents

- `code_of_conduct.pdf` (pdf, 3722 chars)
- `leave_policy.pdf` (pdf, 4407 chars)
- `travel_expense_policy.pdf` (pdf, 3778 chars)

_Approved by: auto (unattended run)_
