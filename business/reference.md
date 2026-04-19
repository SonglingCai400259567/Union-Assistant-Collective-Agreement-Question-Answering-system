Business & Technical Requirements

## Sample questions (assertion tests for LLM)

### 1. When Can a Grievance Be Filed?
- **Reference:** Collective Agreement Articles 33.01, 33.02–33.04
- **Summary:**  
  A grievance can be filed when an employee or the union believes the employer has violated the collective agreement, or in cases of discipline, demotion, or termination.
- **Key Points to Quote:**
  - **33.01:** Defines a grievance as any dispute regarding the interpretation, application, administration, or alleged violation of the agreement.
  - **33.02–33.04:** Outline who can file (individual, group, or union) and the process for submitting a grievance.

### 2. Types of Grievances in the Collective Agreement
- **Policy Grievance (National Level):**  
  Filed by the union on behalf of all employees, usually about broad policy or contract interpretation.
- **Group Grievance:**  
  Filed on behalf of a group of employees affected by the same issue.
- **Individual Grievance:**  
  Filed by or on behalf of a single employee.
- **Key Differences:**  
  - **Scope:** Policy = all employees; Group = multiple; Individual = one.
  - **Initiator:** Union (policy/group) vs. employee/union (individual).

### 3. Steps in the Grievance Procedure
- **Reference:** Article 33.09
- **Summary:**  
  The grievance process typically has three steps:
  1. **First-Level Management:** Initial discussion/filing.
  2. **Intermediate Management:** Escalation if unresolved.
  3. **Chief Executive (or equivalent):** Final internal step.
- **Quote 33.09** for the step-by-step process.

### 4. When Can Steps Be Skipped?
- **Summary:**  
  - If the grievance is about demotion or termination, it can be presented directly at the final step (chief executive).
  - **Reference:** Article 42.02 (Sexual Harassment) may also allow for direct final-level filing.
- **Key Point:**  
  Not all grievances must start at step one—some serious matters go straight to the top.

### 5. Timelines in the Grievance Procedure
- **Reference:** Article 33.21
- **Summary:**  
  - **Demotion/Termination:** Final step only, must be filed within 20 or 40 days (check agreement for specifics).
  - **Most Other Grievances:** Usual timeline is 25 days for each step.
- **Action:**  
  Always check the agreement for the exact number of days for each type of grievance.

### 6. What Happens if Timelines Are Not Met?
- **Summary:**  
  - If you do not file or advance a grievance within the required timelines, the employer may consider the grievance abandoned.
  - **Risk:**  
    Missing a deadline can mean losing the right to pursue the grievance.

---

## Technical Guidance for LLM/RAG
- **Always quote the relevant article numbers** when answering questions.
- **Avoid hallucination:** If the answer is not in the agreement, say so or refer to the correct article.

## Bigger questions

How can we make our LLM more accurate and less prone to hallucination in union contexts?

Can we look into recent academic papers, e.g. arXiv, NeurIPS, ACL, on LLM fineturning, retrieval and hallucination mitigation? Can we experiment with advanced techniques?

Try new ideas - even if they might fail - try different models e.g. Qwen, Yi on our union-spefic tasks - measure accuracy, hallucination and quoting fidelity. Then produce technical reports and data backing up the final models and technologies used
